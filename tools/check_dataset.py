#!/usr/bin/env python3
"""Локально сверить кандидата с экспортом учебного реестра (без сети)."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import re
import sys
import unicodedata
from urllib.parse import parse_qsl, unquote, urlsplit


NAME_HEADERS = {"name", "dataset", "dataset name", "название", "датасет", "название датасета"}
URL_HEADERS = {"url", "link", "dataset url", "dataset link", "ссылка", "ссылка на датасет"}
TRACKING_KEYS = {"fbclid", "gclid", "yclid", "msclkid", "_openstat"}
PERCENT = re.compile(r"%[0-9A-Fa-f]{2}")
UNRESERVED = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._~")


@dataclass(frozen=True)
class Match:
    row: int
    reasons: tuple[str, ...]


def title_key(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join("".join(char if char.isalnum() else " " for char in value).split())


def path_key(path: str) -> str:
    def replace(match: re.Match) -> str:
        char = unquote(match[0], encoding="latin-1")
        return char if char in UNRESERVED else match[0].upper()

    return PERCENT.sub(replace, path).rstrip("/") or "/"


def url_key(value: str) -> tuple | None:
    raw = value.strip()
    if not raw or any(ord(c) <= 32 or ord(c) == 127 for c in raw) or "\\" in raw:
        return None
    try:
        p = urlsplit(raw)
        if p.scheme not in {"https", "http"} or not p.hostname:
            return None
        if p.username is not None or p.password is not None:
            return None
        host = p.hostname.rstrip(".").removeprefix("www.")
        if not host:
            return None
        port = p.port
        if (p.scheme, port) in {("https", 443), ("http", 80)}:
            port = None
        query = tuple(sorted((key, val) for key, val in parse_qsl(
            p.query, keep_blank_values=True, errors="strict", max_num_fields=150,
        ) if key.casefold() not in TRACKING_KEYS and not key.casefold().startswith("utm_")))
        return host, port, path_key(p.path), query
    except (ValueError, UnicodeError):
        return None


def column(headers: list[str], aliases: set[str], label: str) -> int | None:
    found = [i for i, header in enumerate(headers) if title_key(header) in aliases]
    if len(found) > 1:
        raise ValueError(f"неоднозначные колонки для поля «{label}»")
    return found[0] if found else None


def compare(path: Path, delimiter: str, candidate_name: str | None, candidate_url: str | None
            ) -> tuple[list[Match], int, int, int]:
    name = title_key(candidate_name or "")
    url = url_key(candidate_url or "")
    if candidate_name is not None and not name:
        raise ValueError("название пусто после нормализации")
    if candidate_url is not None and url is None:
        raise ValueError("ссылка должна быть полным URL HTTP(S)")
    if not (name or url):
        raise ValueError("нужно передать --name и/или --url")
    hits = []
    screened = unusable = incomplete = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=delimiter, strict=True)
        fields = next(reader, None)
        if not fields:
            raise ValueError("нет строки заголовков")
        name_col = column(fields, NAME_HEADERS, "название")
        url_col = column(fields, URL_HEADERS, "ссылка")
        if name_col is None and url_col is None:
            raise ValueError("нужна колонка name / dataset / название и/или url / ссылка")
        if not (name and name_col is not None or url and url_col is not None):
            raise ValueError("для переданного поля кандидата нет подходящей колонки")
        for row in reader:
            row_number = reader.line_num
            if not any(cell.strip() for cell in row):
                continue
            if len(row) != len(fields):
                raise ValueError(f"строка {row_number}: число колонок отличается от заголовка")
            item_name = title_key(row[name_col]) if name_col is not None else ""
            item_url = url_key(row[url_col]) if url_col is not None else None
            compared_name = bool(name and item_name)
            compared_url = bool(url and item_url)
            if not (compared_name or compared_url):
                unusable += 1
                continue
            screened += 1
            if name and not compared_name or url and not compared_url:
                incomplete += 1
            reasons = []
            if compared_name and name == item_name:
                reasons.append("нормализованное название")
            if compared_url and url == item_url:
                reasons.append("нормализованная ссылка")
            if reasons:
                hits.append(Match(row_number, tuple(reasons)))
    if not screened:
        raise ValueError("в файле нет строк с данными, сопоставимыми с кандидатом")
    return hits, screened, unusable, incomplete


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path, help="локальный CSV/TSV, UTF-8")
    parser.add_argument("--name", help="название проверяемого датасета")
    parser.add_argument("--url", help="ссылка на проверяемый датасет")
    parser.add_argument("--delimiter", choices=["comma", "semicolon", "tab"],
                        help="разделитель; по умолчанию табуляция для TSV и запятая для CSV")
    args = parser.parse_args(argv)
    delim = ({"comma": ",", "semicolon": ";", "tab": "\t"}[args.delimiter]
             if args.delimiter else "\t" if args.registry.suffix.lower() == ".tsv" else ",")
    try:
        hits, screened, unusable, incomplete = compare(args.registry, delim, args.name, args.url)
    except (ValueError, UnicodeError, OSError, csv.Error) as error:
        print(f"Не удалось проверить реестр: {error}", file=sys.stderr)
        return 2
    print(f"Строк сопоставлено: {screened}; без сопоставимых полей: {unusable};"
          f" сопоставлено частично: {incomplete}.")
    if hits:
        print("Возможные совпадения после нормализации:")
        for hit in hits:
            print(f"  строка {hit.row}: {', '.join(hit.reasons)}")
    else:
        print("В переданном файле совпадений по проверенным полям не найдено.")
    print("Это не подтверждает уникальность на всём потоке: проверь актуальный реестр и регистрацию.")
    return 1 if hits else 0


if __name__ == "__main__":
    raise SystemExit(main())
