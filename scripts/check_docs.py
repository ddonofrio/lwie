"""Check local navigation against the tracked tree, including staged snapshots."""
import argparse
import posixpath
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

NOTE = re.compile(r'\.agents/notes/\d{4}-\d{2}-\d{2}-[a-z0-9-]+\.md$')
ENTRY = re.compile(r'\.agents/investigations/[a-z0-9]+(?:-[a-z0-9]+)*\.md$')
STATUS = re.compile(r'^\*\*Status\.\*\* (Open|Confirmed|Rejected|Inconclusive|Unrecorded)\b', re.M)
LINK = re.compile(r'\]\(([^) ]+)\)|<img [^>]*src="([^"]+)"')


def check_note(paths):
    if paths and ('.agents/notes/README.md' not in paths or
                  not any(NOTE.fullmatch(p) for p in paths)):
        return ['Add a dated development note and link it from .agents/notes/README.md']
    return []


def slug(heading):
    return re.sub(r'[^\w -]', '', heading.strip().lower()).replace(' ', '-')


def validate(files):
    errors, links = [], {}
    for path, body in files.items():
        if not path.endswith('.md'):
            continue
        links[path] = set()
        if body.rstrip() + '\n' != body or re.search(r'[ \t]+$', body, re.M):
            errors.append(f'{path}: use a final newline and trim whitespace')
        content = re.sub(r'^```.*?^```[ \t]*$', '', body, flags=re.M | re.S)
        for match in LINK.finditer(content):
            link = match.group(1) or match.group(2)
            url = urlsplit(link)
            if url.scheme:
                continue
            target = posixpath.normpath(posixpath.join(
                posixpath.dirname(path), unquote(url.path))) if url.path else path
            links[path].add(target)
            if target not in files:
                errors.append(f'{path}: missing {link}')
            elif url.fragment and target.endswith('.md'):
                headings = re.findall(r'^#+ +(.+)$', files[target], re.M)
                named = re.findall(r'<a id="([^"]+)"></a>', files[target])
                if unquote(url.fragment) not in {*map(slug, headings), *named}:
                    errors.append(f'{path}: missing anchor {link}')

    def require(path, target):
        if target not in links.get(path, set()):
            errors.append(f'{path}: add a link to {target}')

    for folder in {s.split('/')[0] for s in files if '/' in s} - {'.github'}:
        if f'{folder}/README.md' not in files:
            errors.append(f'Add {folder}/README.md')

    for path in files:
        p = PurePosixPath(path)
        if p.parent == PurePosixPath('.github') and p.stem.casefold() == 'readme':
            errors.append(f'{path}: use the root README.md for the repository homepage')
        if p.name == 'README.md' and len(p.parts) > 1:
            require(str(p.parent.parent / 'README.md'), path)
        if p.name == 'DEVELOPMENT.md':
            require(str(p.with_name('README.md')), path)
        if NOTE.fullmatch(path):
            require('.agents/notes/README.md', path)
        if ENTRY.fullmatch(path):
            require('.agents/investigations/README.md', path)
            if len(STATUS.findall(files[path])) != 1:
                errors.append(f'{path}: state one status, such as **Status.** Open')
        if re.fullmatch(r'modules/[^/]+/[^/]+/(?:plugin/|compute/)?Cargo.toml', path):
            for name in ['README.md', 'DEVELOPMENT.md']:
                if str(p.with_name(name)) not in files:
                    errors.append(f'Add {p.with_name(name)}')
    return errors


def git(*args):
    return subprocess.check_output(['git', *args], encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--staged', action='store_true')
    parser.add_argument('--base')
    args = parser.parse_args()
    files = {}
    for path in git('ls-files', '-z').split('\0'):
        if path:
            files[path] = ''
            if path.endswith('.md'):
                files[path] = git('show', ':' + path) if args.staged else Path(path).read_text(encoding='utf-8')
    errors = validate(files)
    for required in ['README.md', 'AGENTS.md', 'DEVELOPMENT.md', '.agents/notes/README.md']:
        if required not in files:
            errors.append(f'Add {required}')
    if args.staged or args.base:
        scope = ['--cached'] if args.staged else [args.base, 'HEAD']
        errors.extend(check_note(git('diff', '--name-only', *scope).splitlines()))
    if errors:
        sys.exit('\n'.join(errors))
    print(f"Checked {sum(p.endswith('.md') for p in files)} Markdown files and their links.")


if __name__ == '__main__':
    main()
