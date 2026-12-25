import test from 'node:test';
import assert from 'node:assert/strict';
import { CodeVerifier } from '../src/agent/verifier.js';

test('CodeVerifier.sanitizeErrorOutput preserves node:test failing AssertionError diff past 2500 chars', () => {
  const verbosePassing = Array.from({ length: 80 }, (_, i) => `✔ passing test case number ${i} completed cleanly (0.5ms)`);
  const raw = [
    ...verbosePassing,
    '✖ failing tests:',
    'test at test/csv.test.js:12:1',
    '✖ basic csv (1.9ms)',
    "  AssertionError [ERR_ASSERTION]: Expected values to be strictly deep-equal:",
    "  + actual - expected",
    "  + [['a', 'b'], ['1', '2'], ['']]",
    "  - [['a', 'b'], ['1', '2']]",
    'npm ERR! code 1',
    'npm ERR! command failed',
  ].join('\n');

  assert.ok(raw.length > 2500, 'Fixture must exceed 2500 chars to exercise truncation');
  const sanitized = CodeVerifier.sanitizeErrorOutput(raw, 2500);
  assert.ok(sanitized.length <= 2600);
  assert.match(sanitized, /failing tests:/i);
  assert.match(sanitized, /AssertionError/);
  assert.match(sanitized, /\+ actual - expected/);
  assert.match(sanitized, /\['a', 'b'\], \['1', '2'\], \[''\]/);
  assert.ok(!sanitized.includes('npm ERR! code 1'));
  assert.ok(!sanitized.includes('npm ERR! command failed'));
});

test('CodeVerifier.sanitizeErrorOutput preserves pytest FAILURES section past 2500 chars', () => {
  const filler = Array.from({ length: 90 }, (_, i) => `test_module.py::test_ok_${i} PASSED [ 50%]`);
  const raw = [
    ...filler,
    '=================================== FAILURES ===================================',
    '_______________________________ test_parse_edge ________________________________',
    'E       AssertionError: assert 3 == 2',
    'E       +  where 3 = len(rows)',
  ].join('\n');

  assert.ok(raw.length > 2500);
  const sanitized = CodeVerifier.sanitizeErrorOutput(raw, 2500);
  assert.match(sanitized, /FAILURES/);
  assert.match(sanitized, /AssertionError: assert 3 == 2/);
  assert.match(sanitized, /len\(rows\)/);
});

test('CodeVerifier.sanitizeErrorOutput leaves short output untouched minus npm noise', () => {
  const raw = 'line 1\nnpm ERR! code 1\nAssertionError: boom\n';
  const sanitized = CodeVerifier.sanitizeErrorOutput(raw, 2500);
  assert.equal(sanitized, 'line 1\nAssertionError: boom');
});
