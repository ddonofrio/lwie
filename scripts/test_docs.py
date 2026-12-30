import unittest
from check_docs import validate, check_note


class DocumentationTests(unittest.TestCase):
    def setUp(self):
        self.files = {
            'README.md': '# Lwie\n\n[Module](modules/README.md)\n',
            'modules/README.md': '# Modules\n\n[Build](DEVELOPMENT.md#checks)\n',
            'modules/DEVELOPMENT.md': '# Build\n\n## Checks\n',
        }

    def test_valid_tree(self):
        self.assertEqual(validate(self.files), [])

    def test_github_metadata_uses_the_root_readme(self):
        self.files['.github/workflows/check.yml'] = ''
        self.assertEqual(validate(self.files), [])

    def test_github_readme_shadows_the_repository_homepage(self):
        for name in ['README.md', 'Readme.rst', 'readme', 'README.MARKDOWN']:
            with self.subTest(name=name):
                path = '.github/' + name
                files = self.files | {path: '# Repository\n'}
                files['README.md'] += f'[Previously linked]({path})\n'
                self.assertIn('root README.md', str(validate(files)))

    def test_other_project_directories_still_require_their_index(self):
        self.files['tool/file.rs'] = ''
        self.assertIn('Add tool/README.md', validate(self.files))

    def test_link_must_resolve(self):
        self.files['README.md'] += '[Guide](missing.md)\n'
        self.assertIn('missing.md', str(validate(self.files)))

    def test_an_explicit_anchor_resolves(self):
        page = '<a id="old-name"></a>\n\n## New name\n'
        self.assertFalse([e for e in validate({'a.md': '[x](b.md#old-name)\n', 'b.md': page}) if 'anchor' in e])
        self.assertTrue([e for e in validate({'a.md': '[x](b.md#other-name)\n', 'b.md': page}) if 'anchor' in e])

    def test_anchor_must_resolve(self):
        self.files['modules/README.md'] = '[Build](DEVELOPMENT.md#wrong)\n'
        self.assertIn('#wrong', str(validate(self.files)))

    def test_main_directory_must_be_indexed(self):
        self.files['README.md'] = '# Home\n'
        self.assertIn('modules/README.md', str(validate(self.files)))

    def test_local_instructions_must_be_linked(self):
        self.files['modules/README.md'] = '# Module\n'
        self.assertIn('DEVELOPMENT.md', str(validate(self.files)))

    def test_every_module_gets_both_guides(self):
        self.files['modules/chip/model/Cargo.toml'] = ''
        errors = str(validate(self.files))
        self.assertIn('modules/chip/model/README.md', errors)
        self.assertIn('modules/chip/model/DEVELOPMENT.md', errors)

    def test_literals_and_remote_urls(self):
        self.files['README.md'] += '[Site](https://example.org)\n```\n[x](y)\n```\n'
        self.assertEqual(validate(self.files), [])

    def test_investigation_needs_an_index_entry_and_a_status(self):
        index = '.agents/investigations/README.md'
        entry = '.agents/investigations/tile-01.md'
        files = self.files | {
            '.agents/README.md': '# Records\n\n[Journal](investigations/README.md)\n',
            index: '# Journal\n\n[TILE-01](tile-01.md)\n',
            entry: '# TILE-01 · Reuse a tile\n\n**Status.** Rejected · **Opened.** 2026-01-01\n',
        }
        files['README.md'] += '[Records](.agents/README.md)\n'
        self.assertEqual(validate(files), [])
        self.assertIn('add a link to ' + entry, str(validate(files | {index: '# Journal\n'})))
        for body in ['# TILE-01\n', '# TILE-01\n\n**Status.** Done\n']:
            with self.subTest(body=body):
                self.assertIn('state one status', str(validate(files | {entry: body})))

    def test_note_and_index_ship_together(self):
        self.assertTrue(check_note(['sdk/src/lib.rs']))
        self.assertTrue(check_note(['.agents/notes/README.md']))
        self.assertFalse(check_note(['sdk/src/lib.rs', '.agents/notes/2026-01-01-one.md',
                                    '.agents/notes/README.md']))
