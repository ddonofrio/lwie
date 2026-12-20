import unittest
from check_docs import validate, check_note


class DocumentationTests(unittest.TestCase):
    def setUp(self):
        self.files = {
            'README.md': '# Louie\n\n[Module](modules/README.md)\n',
            'modules/README.md': '# Modules\n\n[Build](DEVELOPMENT.md#checks)\n',
            'modules/DEVELOPMENT.md': '# Build\n\n## Checks\n',
        }

    def test_valid_tree(self):
        self.assertEqual(validate(self.files), [])

    def test_link_must_resolve(self):
        self.files['README.md'] += '[Guide](missing.md)\n'
        self.assertIn('missing.md', str(validate(self.files)))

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

    def test_note_and_index_ship_together(self):
        self.assertTrue(check_note(['sdk/src/lib.rs']))
        self.assertTrue(check_note(['.agents/notes/README.md']))
        self.assertFalse(check_note(['sdk/src/lib.rs', '.agents/notes/2026-01-01-one.md',
                                    '.agents/notes/README.md']))
