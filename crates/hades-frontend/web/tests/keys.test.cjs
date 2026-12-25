const test = require('node:test');
const assert = require('node:assert/strict');
const K = require('../keys.js');

const press = (key, more = {}) => ({key, ctrl:false, alt:false, meta:false, repeat:false,
  composing:false, field:false, card:false, form:false, ...more});
const letters = ['c', 'e', 'd', 'n', 'p'];
// One press per row of the table, each where it does something.
const rows = [
  [press('c', {card:true}), 'commit'],
  [press('e', {card:true}), 'edit'],
  [press('d', {card:true}), 'decline'],
  [press('n'), 'next'],
  [press('p'), 'previous'],
  [press('Enter', {ctrl:true, form:true}), 'save'],
  [press('Escape', {form:true}), 'cancel'],
];

test('each row of the key table', () => {
  for (const [p, action] of rows) assert.equal(K.action(p), action, p.key);
  assert.equal(K.action(press('n', {card:true})), 'next');
  assert.equal(K.action(press('p', {form:true})), 'previous');
  assert.equal(K.action(press('Enter', {ctrl:true, form:true, field:true})), 'save');
  assert.equal(K.action(press('Escape', {form:true, field:true})), 'cancel');
  assert.equal(K.action(press('Enter', {form:true, field:true})), null, 'Enter alone is a new line');
  assert.equal(K.action(press('Enter', {ctrl:true})), null, 'no form to save');
  assert.equal(K.action(press('Escape')), null, 'no form to cancel');
  for (const held of ['ctrl', 'alt', 'meta']) {
    assert.equal(K.action(press('Escape', {form:true, [held]:true})), null, held);
  }
  for (const held of ['alt', 'meta']) {
    assert.equal(K.action(press('Enter', {ctrl:true, form:true, [held]:true})), null, held);
  }
  for (const key of ['C', 'E', 'D', 'N', 'P', 'x', 'toString']) {
    assert.equal(K.action(press(key, {card:true})), null, key);
  }
});

test('a letter in a field is a letter', () => {
  for (const key of letters) assert.equal(K.action(press(key, {field:true, card:true, form:true})), null, key);
});

test('a held key decides once', () => {
  for (const [p] of rows) assert.equal(K.action({...p, repeat:true}), null, p.key);
});

test("a letter with Ctrl, Alt or Meta is the browser's", () => {
  for (const key of letters) {
    for (const held of ['ctrl', 'alt', 'meta']) {
      assert.equal(K.action(press(key, {card:true, [held]:true})), null, `${held}+${key}`);
    }
  }
});

test('c outside a card is nothing', () => {
  for (const key of ['c', 'e', 'd']) {
    assert.equal(K.action(press(key)), null, key);
    assert.equal(K.action(press(key, {form:true})), null, key);
  }
});

test('a press while composing is nothing', () => {
  for (const [p] of rows) assert.equal(K.action({...p, composing:true}), null, p.key);
});
