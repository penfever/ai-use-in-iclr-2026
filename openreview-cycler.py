import argparse
import json
from os import getenv
from pathlib import Path
from time import sleep
from typing import Any, List, Optional

import openreview
import requests
from openreview import OpenReviewException, tools
from requests import RequestException, Timeout


COURTESY_DELAY = 0.1
PAGE_SIZE = 200
MAX_ARTIFACT_TIMEOUT = 5.0
# Known invitation suffixes to try when locating submissions
SUBMISSION_INVITATION_SUFFIXES = [
    '/-/Submission',
    '/-/Blind_Submission',
    '/Submission',
    '/Blind_Submission',
    '/-/Full_Submission',
]

DEFAULT_CONFERENCE_PREFIX = 'ICLR.cc/2026/Conference'
ARTIFACTS_DIR = Path(__file__).resolve().parent / 'artifacts'
ARTIFACTS_DIR.mkdir(exist_ok=True)


def http_get_notes(params: dict[str, Any], retries: int = 6, backoff: float = 1.0) -> list:
    """Call the legacy HTTP notes endpoint with retry/backoff."""
    base_url = 'https://api.openreview.net/notes'
    last_error: Optional[str] = None

    for attempt in range(retries):
        try:
            response = requests.get(base_url, params=params, timeout=30)

            if response.status_code == 429 or response.status_code >= 500:
                wait_time = backoff * (2**attempt)
                print(
                    f'HTTP {response.status_code} for params {params}. '
                    f'Backing off {wait_time:.1f}s before retry {attempt + 1}/{retries}...'
                )
                sleep(wait_time)
                continue

            response.raise_for_status()
            data = response.json()
            return data.get('notes', [])

        except requests.RequestException as exc:
            last_error = str(exc)
            wait_time = backoff * (2**attempt)
            print(
                f'HTTP request error for params {params}: {exc}. '
                f'Backing off {wait_time:.1f}s before retry {attempt + 1}/{retries}...'
            )
            sleep(wait_time)

    if last_error:
        print(f'Failed to retrieve notes for params {params}: {last_error}')
    return []


def resolve_submission_invitation(
    client_v2: openreview.api.OpenReviewClient,
    conference_prefix: str,
    delay: float,
) -> tuple[str, object, str]:
    """Return (invitation, note_client, api_version) for submissions."""
    for suffix in SUBMISSION_INVITATION_SUFFIXES:
        invitation = f'{conference_prefix}{suffix}'
        try:
            notes = client_v2.get_notes(invitation=invitation, limit=1)
        except Exception as exc:  # pylint: disable=broad-except
            print(f'Warning: failed to query invitation {invitation}: {exc}')
            notes = []

        sleep(delay)

        if notes:
            print(f'Using submission invitation (API v2): {invitation}')
            return invitation, client_v2, 'v2'

    for suffix in SUBMISSION_INVITATION_SUFFIXES:
        invitation = f'{conference_prefix}{suffix}'
        notes = http_get_notes({'invitation': invitation, 'limit': 1})
        if not notes:
            print(f'Warning: no notes returned from invitation {invitation} via API v1 HTTP.')

        sleep(delay)

        if notes:
            print(f'Using submission invitation (API v1 HTTP): {invitation}')
            return invitation, None, 'v1_http'

    raise RuntimeError(
        f'Unable to locate submission invitation for {conference_prefix}. '
        'Tried suffixes: '
        + ', '.join(SUBMISSION_INVITATION_SUFFIXES)
    )


def fetch_pdf_with_timeout(
    client: openreview.api.OpenReviewClient,
    note_id: str,
    timeout_seconds: float,
    api_version: str,
) -> Optional[bytes]:
    """Retrieve pdf bytes with an upper bound on request time."""
    if api_version == 'v2':
        params = {'id': note_id}
        headers = client.headers.copy()
        headers['content-type'] = 'application/pdf'

        response = client.session.get(
            client.pdf_url,
            params=tools.format_params(params),
            headers=headers,
            timeout=timeout_seconds,
        )
        response = client._OpenReviewClient__handle_response(response)
        return response.content

    response = requests.get(
        'https://api.openreview.net/pdf',
        params={'id': note_id},
        timeout=timeout_seconds,
    )
    if response.status_code == 200:
        return response.content
    if response.status_code == 404:
        raise RequestException(f'PDF not found for {note_id}')
    response.raise_for_status()
    return None


def fetch_submission_notes(
    note_client: object,
    invitation: str,
    limit: int,
    offset: int,
    api_version: str,
) -> list:
    if api_version == 'v2':
        kwargs = {'invitation': invitation, 'limit': limit, 'offset': offset, 'details': 'directReplies'}
        try:
            return note_client.get_notes(**kwargs)
        except Exception:
            kwargs.pop('details', None)
            return note_client.get_notes(**kwargs)

    params = {'invitation': invitation, 'limit': limit, 'offset': offset}
    notes = http_get_notes(params)
    if not notes:
        print(f'Warning: HTTP request for submissions returned no data (offset {offset}).')
    return notes


def extract_content_value(note: object, field: str) -> Any:
    content = getattr(note, 'content', {}) or {}
    if isinstance(note, dict):
        content = note.get('content', {}) or {}
    value = content.get(field)
    if isinstance(value, dict) and 'value' in value:
        return value['value']
    return value


def get_note_id(note: object) -> Optional[str]:
    if isinstance(note, dict):
        return note.get('id')
    return getattr(note, 'id', None)


def get_note_forum(note: object) -> Optional[str]:
    if isinstance(note, dict):
        return note.get('forum')
    return getattr(note, 'forum', None)


def note_to_json(note: object) -> dict:
    to_json = getattr(note, 'to_json', None)
    if callable(to_json):
        return to_json()
    return {
        'id': getattr(note, 'id', None),
        'forum': getattr(note, 'forum', None),
        'content': getattr(note, 'content', {}),
        'signatures': getattr(note, 'signatures', []),
        'readers': getattr(note, 'readers', []),
        'writers': getattr(note, 'writers', []),
    }


def collect_reviews(
    blind_note: object,
    note_client: object,
    api_version: str,
) -> List[dict[str, Any]]:
    reviews: List[dict[str, Any]] = []

    if api_version == 'v2':
        details = getattr(blind_note, 'details', {}) or {}
        direct_replies = details.get('directReplies', []) if isinstance(details, dict) else []
        for reply in direct_replies:
            invitation_id = (
                reply.get('invitation')
                or reply.get('invitationId')
                or reply.get('invitation_id')
            )
            if not invitation_id or not invitation_id.endswith('Official_Review'):
                continue
            signatures = reply.get('signatures') or []
            reviewer_id = signatures[0] if signatures else None
            review_field = (reply.get('content') or {}).get('review')
            if isinstance(review_field, dict):
                review_text = review_field.get('value')
            else:
                review_text = review_field
            if review_text is None:
                review_text = ''
            reviews.append(
                {
                    'invitation': invitation_id,
                    'reviewer_id': reviewer_id,
                    'content': review_text,
                }
            )
        return reviews

    # API v1: fetch all notes in the forum and filter Official_Review
    forum_id = get_note_forum(blind_note)
    if not forum_id:
        return reviews

    try:
        response = requests.get(
            'https://api.openreview.net/notes',
            params={'forum': forum_id, 'offset': 0, 'limit': 1000},
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
        forum_notes = data.get('notes', [])
    except Exception as exc:
        print(f'Warning: failed to fetch forum {forum_id} via API v1 HTTP: {exc}')
        return reviews

    for reply in forum_notes:
        reply_id = reply.get('id') if isinstance(reply, dict) else getattr(reply, 'id', None)
        if reply_id == get_note_id(blind_note):
            continue
        invitation_id = reply.get('invitation', '') if isinstance(reply, dict) else getattr(reply, 'invitation', '')
        if not invitation_id or not invitation_id.endswith('Official_Review'):
            continue
        reviewer_sig = reply.get('signatures', []) if isinstance(reply, dict) else getattr(reply, 'signatures', []) or []
        reviewer_id = reviewer_sig[0] if reviewer_sig else None
        review_text = extract_content_value(reply, 'review') or extract_content_value(reply, 'comments')
        if review_text is None:
            review_text = ''
        reviews.append(
            {
                'invitation': invitation_id,
                'reviewer_id': reviewer_id,
                'content': review_text,
            }
        )

    return reviews


def main() -> None:
    parser = argparse.ArgumentParser(description='Download OpenReview submissions and metadata.')
    parser.add_argument(
        '--max-papers',
        type=int,
        default=100,
        help='Maximum number of papers to process (default: %(default)s)',
    )
    parser.add_argument(
        '--conference-prefix',
        type=str,
        default=DEFAULT_CONFERENCE_PREFIX,
        help='Conference group prefix (e.g., ICLR.cc/2026/Conference).',
    )
    args = parser.parse_args()

    username = getenv('OPENREVIEW_USERNAME')
    password = getenv('OPENREVIEW_PASSWORD')

    client = openreview.api.OpenReviewClient(
        baseurl='https://api2.openreview.net',
        username=username,
        password=password,
    )

    submission_invitation, note_client, api_version = resolve_submission_invitation(
        client,
        args.conference_prefix,
        COURTESY_DELAY,
    )
    metadata_entries = []
    processed = 0
    offset = 0

    while processed < args.max_papers:
        batch_limit = min(PAGE_SIZE, args.max_papers - processed)
        blind_notes = fetch_submission_notes(
            note_client,
            submission_invitation,
            batch_limit,
            offset,
            api_version,
        )
        sleep(COURTESY_DELAY)

        if not blind_notes:
            print('No more blind notes to process.')
            break

        for blind in blind_notes:
            paper_num = getattr(blind, 'number', None)
            if paper_num is None:
                paper_num = extract_content_value(blind, 'number')
            note_id = get_note_id(blind)
            paper_num_str = str(paper_num) if paper_num is not None else (note_id or 'unknown')
            title = extract_content_value(blind, 'title') or ''
            metadata_entry = {
                'paper_number': paper_num if paper_num is not None else paper_num_str,
                'title': title,
                'blind_note_id': note_id,
                'blind_note': note_to_json(blind),
                'pdf_path': None,
                'pdf_fetch_error': None,
                'full_note_id': None,
                'full_note': None,
                'reviews': [],
            }

            note_id = get_note_id(blind)
            try:
                pdf_bytes = fetch_pdf_with_timeout(client, note_id, MAX_ARTIFACT_TIMEOUT, api_version) if note_id else None
            except (OpenReviewException, Timeout, RequestException) as exc:
                pdf_bytes = None
                print(f'Paper {paper_num}: failed to fetch PDF ({exc})')
                metadata_entry['pdf_fetch_error'] = str(exc)
            finally:
                sleep(COURTESY_DELAY)

            if pdf_bytes:
                pdf_path = ARTIFACTS_DIR / f'paper_{paper_num_str}.pdf'
                pdf_path.write_bytes(pdf_bytes)
                metadata_entry['pdf_path'] = str(pdf_path)

            full_note = None
            if api_version == 'v2' and paper_num is not None:
                try:
                    full = client.get_notes(invitation=submission_invitation, number=paper_num, limit=1)
                except OpenReviewException as exc:
                    print(f'Paper {paper_num_str}: failed to fetch full note ({exc})')
                except Exception as exc:
                    print(f'Paper {paper_num_str}: failed to fetch full note ({exc})')
                else:
                    full_note = full[0] if full else None  # contains real author info when you’re allowed to see it
                finally:
                    sleep(COURTESY_DELAY)

            if full_note:
                metadata_entry['full_note_id'] = full_note.id
                metadata_entry['full_note'] = note_to_json(full_note)

            print(
                f'Paper {paper_num_str}: {title}, full note: {full_note is not None}, '
                f'pdf fetched: {pdf_bytes is not None}'
            )

            # Process reviews
            for review in collect_reviews(blind, note_client, api_version):
                metadata_entry['reviews'].append(review)

            metadata_entries.append(metadata_entry)
            processed += 1
            if processed >= args.max_papers:
                break

        offset += batch_limit

    sanitized_prefix = args.conference_prefix.replace('/', '_')
    metadata_filename = f'{sanitized_prefix}_submissions_metadata.json'
    metadata_path = ARTIFACTS_DIR / metadata_filename
    metadata_path.write_text(json.dumps(metadata_entries, indent=2), encoding='utf-8')
    print(f'Saved metadata for {len(metadata_entries)} papers to {metadata_path}')


if __name__ == '__main__':
    main()
