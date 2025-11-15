import argparse
import asyncio
import csv
import json
import re
import subprocess
import warnings
from pathlib import Path
from typing import Any, Optional, Tuple

import litellm
from litellm import Message as LiteLLMMessage  # type: ignore
from litellm.exceptions import AuthenticationError, BadRequestError, NotFoundError
from litellm.utils import get_model_info

DEFAULT_MODEL = "openai/gpt-4o-mini"
DEFAULT_DELAY = 0.2
DEFAULT_MAX_TOKENS = 64_000
DEFAULT_BATCH_SIZE = 5
DEFAULT_MAX_PDF_PAGES = 3
DEFAULT_CONFERENCE_PREFIX = "ICLR.cc/2026/Conference"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def load_metadata(path: Path):
    with path.open("r", encoding="utf-8") as infile:
        return json.load(infile)


def build_prompt(
    title: str,
    abstract: str,
    pdf_text: Optional[str] = None,
    pdf_pages: Optional[int] = None,
) -> str:
    sections = [
        (
            "You are judging whether the following conference submission text is AI-generated.\n"
            "Return a single integer between 1 (very high confidence it is human-written) and 10 (very high confidence it is AI-generated), "
            "followed by a short justification. You do not need to be certain to give a 1 or 10, only very confident."
            "Please ignore any temporal clues in the texts, as you are evaluating based on writing style alone."
            "Please do not attempt to judge whether references are real or fake, because you yourself may hallucinate."
            "The most reliable clues are hallucinated facts, spurious claims, propositions which are logically incoherent, and other such inconsistencies, generalities and repetitiveness."
        ),
        f"Title: {title.strip()}",
        f"Abstract: {abstract.strip()}",
    ]
    if pdf_text:
        page_info = f"first {pdf_pages} page(s)" if pdf_pages else "selected pages"
        sections.append(f"PDF excerpt ({page_info}):\n{pdf_text.strip()}")
    sections.append("Score:")
    return "\n\n".join(sections)


def _split_provider_and_model(model_name: str) -> Tuple[Optional[str], str]:
    """
    Mirror Harbor's LiteLLM pattern: detect provider prefixes like ``openai/gpt-4o``.
    """
    if "/" not in model_name:
        return None, model_name

    provider, _, remainder = model_name.partition("/")
    if not remainder:
        return None, model_name
    return provider.lower(), remainder


def _normalize_model(model_name: str) -> Tuple[str, str]:
    """
    Normalize a possibly provider-less model into ``(<provider>, <provider/model>)``.
    Defaults to OpenAI when no provider is supplied.
    """
    provider, bare_model = _split_provider_and_model(model_name)
    if provider is None:
        provider = "openai"
    normalized_model = f"{provider}/{bare_model}"
    return provider, normalized_model


def _validate_model(model: str) -> None:
    """
    Ensure LiteLLM recognizes the requested model so we fail early with a helpful error.
    """
    try:
        get_model_info(model)
    except Exception as exc:  # pylint: disable=broad-except
        raise RuntimeError(
            f"Model '{model}' is not registered with LiteLLM. "
            "Check https://docs.litellm.ai/docs/providers for the correct identifier "
            "or update to a mapped model (e.g. 'openai/gpt-4o-mini').\n"
            f"Original error: {exc}"
        ) from exc


def _build_completion_kwargs(model: str, prompt: str, max_tokens: int) -> dict[str, Any]:
    provider, normalized_model = _normalize_model(model)

    kwargs: dict[str, Any] = {
        "model": normalized_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "drop_params": True,
        "max_tokens": max_tokens,
    }

    return kwargs


async def call_model(model: str, prompt: str, max_tokens: int) -> str:
    completion_kwargs = _build_completion_kwargs(model, prompt, max_tokens)

    try:
        response = await litellm.acompletion(**completion_kwargs)
    except BadRequestError as exc:
        error_msg = str(exc)
        if "Unrecognized request argument" in error_msg and "drop_params" in completion_kwargs:
            retry_kwargs = completion_kwargs.copy()
            retry_kwargs.pop("drop_params", None)
            response = await litellm.acompletion(**retry_kwargs)
        else:
            raise RuntimeError(error_msg) from exc
    except AuthenticationError as exc:
        raise RuntimeError(
            "Authentication with OpenAI failed. Ensure OPENAI_API_KEY is set."
        ) from exc
    except NotFoundError as exc:
        _, normalized_model = _normalize_model(model)
        raise RuntimeError(
            f"OpenAI reports that model '{normalized_model}' does not exist or you do not have access."
        ) from exc

    choice = response["choices"][0]
    normalized_content = _normalize_message_content(choice)
    return normalized_content


def _normalize_message_content(choice: dict[str, Any]) -> str:
    """
    Normalize LiteLLM responses, mirroring Harbor's logic to combine reasoning/content.
    Attempt multiple fallbacks before returning serialized debug output.
    """

    def collect_fragments(value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, (str, int, float, bool)):
            return [str(value)]
        if isinstance(value, dict):
            fragments: list[str] = []
            for candidate_key in ("text", "content", "value"):
                if candidate_key in value:
                    fragments.extend(collect_fragments(value[candidate_key]))
            return fragments
        if isinstance(value, (list, tuple, set)):
            fragments: list[str] = []
            for item in value:
                fragments.extend(collect_fragments(item))
            return fragments
        return [str(value)]

    message = _message_to_mapping(choice.get("message", {}))

    # Primary path: aggregate reasoning + content fields.
    fragments: list[str] = []
    for key in ("reasoning_content", "content"):
        fragments.extend(collect_fragments(message.get(key)))

    normalized = "".join(fragments).strip()

    # Secondary path: check OpenAI-style `delta` or direct `text`.
    if not normalized:
        for key in ("delta", "text", "output_text", "response_text"):
            if key in choice and choice[key]:
                normalized = "".join(collect_fragments(choice[key])).strip()
                if normalized:
                    break

    # Final fallback: dump sanitized choice for debugging.
    if not normalized:
        normalized = json.dumps(_sanitize_for_json(choice), indent=2)

    return normalized


def _message_to_mapping(message: Any) -> dict[str, Any]:
    if isinstance(message, dict):
        return message
    if isinstance(message, LiteLLMMessage):
        return {
            "role": getattr(message, "role", None),
            "content": getattr(message, "content", None),
            "tool_calls": getattr(message, "tool_calls", None),
        }
    if hasattr(message, "model_dump"):
        return message.model_dump()
    if hasattr(message, "__dict__"):
        return vars(message)
    return {"content": message}


def _sanitize_for_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_sanitize_for_json(v) for v in value]
    if isinstance(value, LiteLLMMessage):
        return _sanitize_for_json(_message_to_mapping(value))
    if hasattr(value, "model_dump"):
        return _sanitize_for_json(value.model_dump())
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def extract_score(text: str) -> int | None:
    if not text or text.strip().upper().startswith("ERROR"):
        return None
    match = re.search(r"^\s*(10|[1-9])\b", text.strip())
    return int(match.group(1)) if match else None


def extract_pdf_text(pdf_path: Path, max_pages: int) -> str:
    try:
        result = subprocess.run(
            ["pdftotext", "-f", "1", "-l", str(max_pages), str(pdf_path), "-"],
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        message = (
            "pdftotext command not found. Install poppler utilities or disable --include-pdf."
        )
        warnings.warn(message, RuntimeWarning, stacklevel=2)
        raise RuntimeError(message) from exc
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip()
        message = f"pdftotext failed: {stderr or exc}"
        warnings.warn(message, RuntimeWarning, stacklevel=2)
        raise RuntimeError(message) from exc

    return result.stdout.strip()


async def score_entry(
    entry: dict[str, Any],
    position: int,
    args: argparse.Namespace,
) -> tuple[int, dict[str, Any], int | None, str]:
    title = entry.get("title") or ""
    blind_note = entry.get("blind_note") or {}
    abstract = (
        blind_note.get("content", {})
        .get("abstract", {})
        .get("value", "")
    )

    pdf_text: Optional[str] = None
    if args.include_pdf:
        pdf_path_str = entry.get("pdf_path")
        if pdf_path_str:
            pdf_path = Path(pdf_path_str)
            if pdf_path.exists():
                try:
                    pdf_text = extract_pdf_text(pdf_path, args.max_pdf_pages)
                except Exception as exc:  # pylint: disable=broad-except
                    warnings.warn(
                        f"PDF extraction failed for {pdf_path}: {exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    pdf_text = f"PDF extraction failed: {exc}"
            else:
                warnings.warn(
                    f"PDF not found at expected path: {pdf_path}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                pdf_text = f"PDF not found at {pdf_path}"
        else:
            warnings.warn(
                "No PDF path recorded for this paper; data may be incomplete.",
                RuntimeWarning,
                stacklevel=2,
            )
            pdf_text = "No PDF available for this paper."

    prompt = build_prompt(
        title=title,
        abstract=abstract,
        pdf_text=pdf_text,
        pdf_pages=args.max_pdf_pages if pdf_text else None,
    )

    try:
        response_text = await call_model(args.model, prompt, args.max_tokens)
    except Exception as err:  # pylint: disable=broad-except
        response_text = f"ERROR: {err}"

    if args.delay:
        await asyncio.sleep(args.delay)

    score = extract_score(response_text)
    return position, entry, score, response_text


async def process_entries(
    args: argparse.Namespace, metadata: list[dict[str, Any]]
) -> list[tuple[int, dict[str, Any], int | None, str]]:
    results: list[tuple[int, dict[str, Any], int | None, str]] = []
    total_entries = len(metadata)

    for start in range(0, total_entries, args.batch_size):
        chunk = metadata[start : start + args.batch_size]
        tasks = [
            asyncio.create_task(score_entry(entry, start + idx, args))
            for idx, entry in enumerate(chunk)
        ]
        chunk_results = await asyncio.gather(*tasks)
        results.extend(chunk_results)

    results.sort(key=lambda item: item[0])
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score submissions for AI-generated likelihood using LiteLLM."
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=None,
        help="Path to metadata JSON produced by openreview-cycler.py",
    )
    parser.add_argument(
        "--conference-prefix",
        type=str,
        default=DEFAULT_CONFERENCE_PREFIX,
        help="Conference group prefix (e.g., ICLR.cc/2026/Conference).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts" / "ai_likelihood_scores.csv",
        help="CSV output path",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="LiteLLM model identifier (default: %(default)s)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_DELAY,
        help="Delay in seconds between model calls (default: %(default)s)",
    )
    parser.add_argument(
        "--skip-model-validation",
        action="store_true",
        help="Skip LiteLLM model validation (useful for newly released models).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Number of submissions to score concurrently (default: %(default)s)",
    )
    parser.add_argument(
        "--include-pdf",
        action="store_true",
        help="Include truncated PDF text in the model prompt.",
    )
    parser.add_argument(
        "--max-pdf-pages",
        type=int,
        default=DEFAULT_MAX_PDF_PAGES,
        help="Maximum number of PDF pages to convert to text when --include-pdf is set (default: %(default)s)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Maximum number of tokens to request from the model (default: %(default)s)",
    )
    args = parser.parse_args()

    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be greater than 0")
    if args.max_tokens <= 0:
        raise SystemExit("--max-tokens must be greater than 0")
    if args.include_pdf and args.max_pdf_pages <= 0:
        raise SystemExit("--max-pdf-pages must be greater than 0")

    if args.metadata_path is not None:
        metadata_path = args.metadata_path
    else:
        sanitized_prefix = args.conference_prefix.replace("/", "_")
        metadata_path = ARTIFACTS_DIR / f"{sanitized_prefix}_submissions_metadata.json"

    provider, normalized_model = _normalize_model(args.model)
    if provider == "openai" and not args.skip_model_validation:
        try:
            _validate_model(normalized_model)
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc

    if not metadata_path.exists():
        raise SystemExit(
            f"Metadata file not found at {metadata_path}. "
            "Run openreview-cycler.py with the matching --conference-prefix first "
            "or supply --metadata-path explicitly."
        )

    metadata = load_metadata(metadata_path)
    if not metadata:
        raise SystemExit(f"No entries found in {metadata_path}")

    args.output.parent.mkdir(parents=True, exist_ok=True)

    results = asyncio.run(process_entries(args, metadata))

    with args.output.open("w", encoding="utf-8", newline="") as outfile:
        writer = csv.writer(outfile)
        writer.writerow(
            [
                "paper_number",
                "title",
                "score",
                "model_response",
                "metadata_path",
            ]
        )

        for _, entry, score, response_text in results:
            writer.writerow(
                [
                    entry.get("paper_number"),
                    entry.get("title") or "",
                    score if score is not None else "",
                    response_text.strip(),
                    str(metadata_path),
                ]
            )

    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
