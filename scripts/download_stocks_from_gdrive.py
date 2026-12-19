#!/usr/bin/env python3
"""Download stock data folder from Google Drive into data/raw/stocks.

Usage:
  export GDRIVE_STOCKS_URL="https://drive.google.com/drive/folders/..."
  python scripts/download_stocks_from_gdrive.py

  # Interactive file picker (requires fzf + Drive API credentials)
  python scripts/download_stocks_from_gdrive.py --interactive

Optional:
  python scripts/download_stocks_from_gdrive.py --url "$GDRIVE_STOCKS_URL" --output data/raw/stocks

Interactive mode authentication (same env vars as upload script):
  GDRIVE_SERVICE_ACCOUNT_FILE  — path to service-account JSON key
  GDRIVE_CLIENT_SECRET_FILE    — path to OAuth client secrets JSON (alternative)
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from cli.legacy import rename_options
from logger import setup_component_logger

_RENAMED = {"--dest": "--output"}


load_dotenv(find_dotenv())

logger = setup_component_logger("download_stocks_from_gdrive")

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a Google Drive folder into data/raw/stocks."
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Google Drive folder URL. Defaults to GDRIVE_STOCKS_URL env var.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("data/raw/stocks"),
        help="Destination directory (default: data/raw/stocks).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce download output verbosity.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Pick individual files from the Drive folder with fzf (requires fzf + Drive API credentials).",
    )
    return parser.parse_args(rename_options(sys.argv[1:], _RENAMED))


def extract_folder_id(url: str) -> str:
    patterns = [
        r"/folders/([a-zA-Z0-9_-]+)",
        r"[?&]id=([a-zA-Z0-9_-]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    raise ValueError(f"Could not parse folder ID from URL: {url}")


def get_drive_service():
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google.oauth2.service_account import Credentials as SACredentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
    except ImportError as exc:
        raise ImportError(
            "Missing Google Drive dependencies. Install with: "
            "uv add google-api-python-client google-auth google-auth-oauthlib"
        ) from exc

    sa_file = os.getenv("GDRIVE_SERVICE_ACCOUNT_FILE")
    if sa_file:
        creds = SACredentials.from_service_account_file(sa_file, scopes=SCOPES)
        return build("drive", "v3", credentials=creds)

    client_secret = os.getenv("GDRIVE_CLIENT_SECRET_FILE")
    if not client_secret:
        raise OSError(
            "Set either GDRIVE_SERVICE_ACCOUNT_FILE or GDRIVE_CLIENT_SECRET_FILE."
        )

    token_file = os.getenv(
        "GDRIVE_TOKEN_FILE", str(Path("scripts/.gdrive_download_token.json"))
    )
    creds = None
    token_path = Path(token_file)
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(client_secret, SCOPES)
            creds = flow.run_local_server(port=0)
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(creds.to_json(), encoding="utf-8")

    return build("drive", "v3", credentials=creds)


def download_file_via_api(service, file_id: str, dest_path: Path) -> None:
    from googleapiclient.http import MediaIoBaseDownload

    request = service.files().get_media(fileId=file_id)
    # Download beside the target and rename on success, so a failed transfer
    # leaves any good existing copy untouched and no partial file (#1274).
    part_path = dest_path.with_name(dest_path.name + ".part")
    try:
        with part_path.open("wb") as fh:
            downloader = MediaIoBaseDownload(fh, request)
            done = False
            while not done:
                _, done = downloader.next_chunk()
        os.replace(part_path, dest_path)
    except BaseException:
        part_path.unlink(missing_ok=True)
        raise


_FOLDER_MIME = "application/vnd.google-apps.folder"


def list_folder_files(service, folder_id: str, prefix: str = "") -> list[dict]:
    """List files under a Drive folder, descending into subfolders.

    Mirrors ``gdown.download_folder`` (which is recursive) so the authenticated
    and public paths produce the same tree, e.g. ``daily/AAPL/<file>`` (#1553).

    Returns
    -------
    list[dict]
        ``{"id", "name"}`` entries where ``name`` is the path relative to the
        listed folder, with ``/`` separators.
    """
    files: list[dict] = []
    page_token = None
    while True:
        resp = (
            service.files()
            .list(
                q=f"'{folder_id}' in parents and trashed = false",
                fields="nextPageToken, files(id, name, mimeType)",
                pageSize=1000,
                pageToken=page_token,
            )
            .execute()
        )
        for entry in resp.get("files", []):
            rel_name = f"{prefix}{entry['name']}"
            if entry.get("mimeType") == _FOLDER_MIME:
                files.extend(list_folder_files(service, entry["id"], f"{rel_name}/"))
            else:
                files.append({"id": entry["id"], "name": rel_name})
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return files


def _destination_path(destination: Path, relative_name: str) -> Path:
    """Resolve a listed name under *destination*, creating parent folders."""
    out_path = (destination / relative_name).resolve()
    # Drive names may contain ".." or "/"; never write outside the destination.
    if not out_path.is_relative_to(destination.resolve()):
        raise ValueError(f"Refusing to write outside {destination}: {relative_name}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return out_path


def pick_files_with_fzf(files: list[dict]) -> list[dict]:
    """Let the user pick files; empty if they cancel, RuntimeError if fzf fails."""
    fzf_path = shutil.which("fzf")
    if not fzf_path:
        raise RuntimeError("fzf not found. Install with: brew install fzf")

    # Drive allows equal names and any character in them, so selections come
    # back by position (hidden from the list), in NUL-separated records.
    entries = "\0".join(f"{i}\t{f['name']}" for i, f in enumerate(files))
    result = subprocess.run(  # noqa: S603 -- fzf_path is resolved via shutil.which, not user input
        [
            fzf_path,
            "--multi",
            "--read0",
            "--print0",
            "--delimiter=\t",
            "--with-nth=2..",
            "--prompt=Select files to download (TAB=multi-select, ENTER=confirm)> ",
        ],
        input=entries,
        capture_output=True,
        text=True,
    )
    if result.returncode in (1, 130):  # no match, or cancelled with Esc/Ctrl-C
        return []
    if result.returncode != 0:
        raise RuntimeError(
            f"fzf failed (exit {result.returncode}): {result.stderr.strip()}"
        )

    return [
        files[int(record.split("\t", 1)[0])]
        for record in result.stdout.split("\0")
        if record
    ]


def _resolve_url(cli_url: str | None) -> str:
    url = cli_url or os.getenv("GDRIVE_STOCKS_URL")
    if not url:
        raise ValueError(
            "Missing Google Drive URL. Set GDRIVE_STOCKS_URL or pass --url."
        )
    return url


def _download_files(service, files: list[dict], destination: Path) -> int:
    """Download *files* under *destination* and return the exit status."""
    # Drive allows equal names in one folder; locally the last one would win.
    # Case is ignored because macOS and Windows do so by default.
    paths = [os.path.normpath(f["name"]).casefold() for f in files]
    counts = Counter(paths)
    clashing = [
        f"{f['name']} (id {f['id']})"
        for f, path in zip(files, paths, strict=True)
        if counts[path] > 1
    ]
    if clashing:
        logger.error(
            "Nothing downloaded, these files share a destination: {}. Rename "
            "them in Drive, or pick one of each with --interactive.",
            ", ".join(clashing),
        )
        return 2

    logger.info("Downloading {} file(s) into: {}", len(files), destination)
    downloaded = 0
    for f in files:
        logger.info("Downloading {}...", f["name"])
        try:
            out_path = _destination_path(destination, f["name"])
            download_file_via_api(service, f["id"], out_path)
            downloaded += 1
            logger.info("OK: {}", f["name"])
        except Exception as exc:
            logger.error("FAIL: {} — {}", f["name"], exc)

    logger.info("Download complete. Successful: {}/{}", downloaded, len(files))
    return 0 if downloaded == len(files) else 1


def main() -> int:
    args = parse_args()

    try:
        url = _resolve_url(args.url)
    except ValueError as exc:
        logger.error(exc)
        return 2

    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=True)

    if args.interactive:
        try:
            folder_id = extract_folder_id(url)
            service = get_drive_service()
            remote_files = list_folder_files(service, folder_id)
        except Exception as exc:
            logger.error(exc)
            return 2

        if not remote_files:
            logger.warning("No files found in the Drive folder.")
            return 1

        try:
            selected = pick_files_with_fzf(remote_files)
        except RuntimeError as exc:
            logger.error(exc)
            return 2
        if not selected:
            logger.info("No files selected. Exiting.")
            return 0

        return _download_files(service, selected, destination)

    # Use Drive API (authenticated) if credentials are available, otherwise fall
    # back to gdown which requires the folder to be publicly shared.
    has_credentials = bool(
        os.getenv("GDRIVE_SERVICE_ACCOUNT_FILE")
        or os.getenv("GDRIVE_CLIENT_SECRET_FILE")
    )

    if has_credentials:
        try:
            folder_id = extract_folder_id(url)
            service = get_drive_service()
            remote_files = list_folder_files(service, folder_id)
        except Exception as exc:
            logger.error(exc)
            return 2

        if not remote_files:
            logger.warning("No files found in the Drive folder.")
            return 1

        return _download_files(service, remote_files, destination)

    try:
        import gdown
    except ImportError:
        logger.error("Missing dependency 'gdown'. Install with: uv add gdown")
        return 3

    logger.info("Downloading Google Drive folder into: {}", destination)
    logger.info("URL source: {}", "--url" if args.url else "GDRIVE_STOCKS_URL")

    downloaded_files = gdown.download_folder(
        url=url,
        output=str(destination),
        quiet=args.quiet,
    )

    if not downloaded_files:
        logger.warning(
            "No files were downloaded. Verify folder sharing permissions and URL."
        )
        return 1

    logger.info("Download complete. Files downloaded: {}", len(downloaded_files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
