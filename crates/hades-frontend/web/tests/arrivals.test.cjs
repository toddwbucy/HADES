const test = require('node:test');
const assert = require('node:assert/strict');
const A = require('../arrivals.js');

const person = {name:'laptop', role:'person', user:'laptop'};
const agent = (name = 'reader') => ({name, role:'agent', user:name});
const mark = (id, start, added_by = agent(), held_proposal = null) =>
  ({id, added_by, anchor:{start}, held_proposal});
const proposal = (id, proposed_by = agent()) => ({id, proposed_by});
const create = () => A.create(m => m.anchor.start);
const none = (arrivals, ...ids) => ids.forEach(id => assert.equal(arrivals.isNew(id), false, id));

test('the first read brings nothing', () => {
  const arrivals = create();
  arrivals.read('ws/doc', [mark('a', 1), mark('b', 2, person, proposal('p1'))]);
  assert.deepEqual(arrivals.unseen(), []);
  none(arrivals, 'a', 'b');
  assert.equal(arrivals.next('a'), null);
  assert.equal(arrivals.previous('a'), null);
});

test('three marks by an agent are three new from reader', () => {
  const arrivals = create();
  arrivals.read('ws/doc', []);
  const marks = [mark('a', 1), mark('b', 2), mark('c', 3)];
  arrivals.read('ws/doc', marks);
  assert.deepEqual(arrivals.unseen(), [{name:'reader', count:3}]);
  assert.equal(arrivals.isNew('b'), true);
  arrivals.read('ws/doc', marks);
  assert.deepEqual(arrivals.unseen(), [{name:'reader', count:3}], 'a later read keeps them');
});

test("an answer on the person's question is new", () => {
  const arrivals = create();
  arrivals.read('ws/doc', [mark('q', 1, person)]);
  arrivals.read('ws/doc', [mark('q', 1, person, proposal('p1'))]);
  assert.equal(arrivals.isNew('q'), true);
  assert.deepEqual(arrivals.unseen(), [{name:'reader', count:1}]);
  arrivals.seen('q');
  arrivals.read('ws/doc', [mark('q', 1, person, proposal('p1'))]);
  assert.equal(arrivals.isNew('q'), false, 'the same proposal is not news');
  arrivals.read('ws/doc', [mark('q', 1, person, proposal('p2', agent('second')))]);
  assert.equal(arrivals.isNew('q'), true, 'another proposal is');
  assert.deepEqual(arrivals.unseen(), [{name:'second', count:1}]);
  arrivals.seen('q');
  arrivals.read('ws/doc', [mark('q', 1, person)]);
  assert.equal(arrivals.isNew('q'), false, 'a proposal that went away is not news');
});

test("the person's own marks are never new", () => {
  const arrivals = create();
  arrivals.read('ws/doc', [mark('old', 1, person)]);
  arrivals.read('ws/doc', [mark('old', 1, person, proposal('p1', person)), mark('mine', 2, person),
    mark('held', 3, person, proposal('p2', person))]);
  assert.deepEqual(arrivals.unseen(), []);
  none(arrivals, 'old', 'mine', 'held');
  assert.equal(arrivals.next('mine'), null);
});

test('two agents are counted apart', () => {
  const arrivals = create();
  arrivals.read('ws/doc', []);
  arrivals.read('ws/doc', [mark('a', 1, agent('zed')), mark('b', 2, agent('beta')), mark('c', 3, agent('alpha'))]);
  assert.deepEqual(arrivals.unseen(),
    [{name:'alpha', count:1}, {name:'beta', count:1}, {name:'zed', count:1}]);
  arrivals.read('ws/doc', [mark('a', 1, agent('zed')), mark('b', 2, agent('beta')), mark('c', 3, agent('alpha')),
    mark('d', 4, agent('zed'))]);
  assert.deepEqual(arrivals.unseen(),
    [{name:'zed', count:2}, {name:'alpha', count:1}, {name:'beta', count:1}]);
});

test('a seen mark leaves the count and stays in the steps', () => {
  const arrivals = create();
  arrivals.read('ws/doc', [mark('old', 9, person)]);
  arrivals.read('ws/doc', [mark('old', 9, person), mark('a', 1), mark('b', 2)]);
  arrivals.seen('a');
  arrivals.seen('old');
  arrivals.seen('absent');
  assert.equal(arrivals.isNew('a'), false);
  assert.deepEqual(arrivals.unseen(), [{name:'reader', count:1}]);
  assert.equal(arrivals.next('b'), 'a');
  assert.equal(arrivals.previous('b'), 'a');
  arrivals.read('ws/doc', [mark('old', 9, person), mark('a', 1, agent(), proposal('p1')), mark('b', 2)]);
  assert.equal(arrivals.isNew('a'), true, 'another agent proposal makes a seen mark new again');
  assert.equal(arrivals.isNew('old'), false, 'seeing a mark that did not arrive records nothing');
});

test('the steps follow the text and wrap', () => {
  const arrivals = create();
  arrivals.read('ws/doc', []);
  arrivals.read('ws/doc', [mark('lost', null), mark('late', 30), mark('tie-b', 10), mark('tie-a', 10), mark('first', 0)]);
  const order = ['first', 'tie-a', 'tie-b', 'late', 'lost'];
  order.forEach((id, i) => {
    assert.equal(arrivals.next(id), order[(i + 1) % order.length]);
    assert.equal(arrivals.previous(id), order[(i + order.length - 1) % order.length]);
  });
  for (const id of ['absent', null, undefined]) {
    assert.equal(arrivals.next(id), 'first');
    assert.equal(arrivals.previous(id), 'lost');
  }
});

test('another document starts over', () => {
  const arrivals = create();
  arrivals.read('ws/one', []);
  arrivals.read('ws/one', [mark('a', 1)]);
  arrivals.read('ws/two', [mark('b', 1)]);
  assert.deepEqual(arrivals.unseen(), []);
  none(arrivals, 'a', 'b');
  assert.equal(arrivals.next('a'), null);
  arrivals.read('ws/one', [mark('a', 1), mark('c', 2)]);
  assert.deepEqual(arrivals.unseen(), [], 'coming back is a first read again');
});

test('a mark that is gone leaves the list', () => {
  const arrivals = create();
  arrivals.read('ws/doc', []);
  arrivals.read('ws/doc', [mark('a', 1), mark('b', 2)]);
  arrivals.seen('a');
  arrivals.read('ws/doc', [mark('b', 2)]);
  assert.equal(arrivals.next('b'), 'b');
  arrivals.read('ws/doc', []);
  assert.deepEqual(arrivals.unseen(), []);
  none(arrivals, 'a', 'b');
  assert.equal(arrivals.next('b'), null);
  arrivals.read('ws/doc', [mark('a', 1)]);
  assert.equal(arrivals.isNew('a'), true, 'a mark that comes back is judged as one that appeared');
});
