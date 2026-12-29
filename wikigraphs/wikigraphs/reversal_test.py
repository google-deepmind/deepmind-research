# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Regression tests for inverse relations and paired evaluation."""

import unittest

from wikigraphs import reversal


class RelationIndexTest(unittest.TestCase):

  def test_issue_722(self):
    probe = reversal.Probe('Mary Lee Woods', 'son', 'Tim Berners-Lee', 'mother')
    forward = "Who is Mary Lee Woods' son?"
    reverse = "Who is Tim Berners-Lee's mother?"
    self.assertEqual(probe.questions(), (forward, reverse))
    baseline = reversal.RelationIndex()
    baseline.add(probe.owner, probe.role, probe.person)
    scores = reversal.evaluate([probe], baseline.answer)
    self.assertEqual(scores['forward_only'], 1)

    index = reversal.RelationIndex.from_edges(
        ['Mary Lee Woods\tmother_to_son\tTim Berners-Lee'],
        {'mother_to_son': ('son', 'mother')})
    self.assertEqual(index.answer(reverse), ['Mary Lee Woods'])
    self.assertEqual(index.answer(forward), ['Tim Berners-Lee'])
    self.assertEqual(index.answer('Who is Tim Berners-Lee’s mother?'),
                     ['Mary Lee Woods'])
    self.assertEqual(reversal.evaluate([probe], index.answer)['both'], 1)

  def test_son_does_not_imply_mother(self):
    index = reversal.RelationIndex.from_edges(
        ['Alex\tson\tSam'], {'son': ('son', 'parent')})
    self.assertEqual(index.answer("Who is Sam's parent?"), ['Alex'])
    for role in ('mother', 'father', 'son'):
      self.assertEqual(index.lookup('Sam', role), [])

  def test_multiple_answers_and_duplicate_edges(self):
    index = reversal.RelationIndex()
    index.add('Ada', 'son', 'Sam', 'mother')
    index.add('Jo', 'son', 'Sam', 'father')
    index.add('Ada', 'son', 'Ben', 'mother')
    index.add('Sam', 'mother', 'Ada', 'son')
    self.assertEqual(index.lookup('Ada', 'son'), ['Ben', 'Sam'])
    self.assertEqual(index.lookup('Sam', 'mother'), ['Ada'])
    self.assertEqual(index.lookup('Sam', 'father'), ['Jo'])
    self.assertEqual(len(index.to_edges()), 6)

  def test_symmetric_and_unmapped_edges(self):
    index = reversal.RelationIndex.from_edges(
        ['a\tspouse\tb', 'a\tknows\tB'], {'spouse': ('spouse', 'spouse')})
    self.assertCountEqual(index.to_edges(),
                          ['a\tspouse\tb', 'b\tspouse\ta', 'a\tknows\tB'])
    self.assertEqual(index.lookup('B', 'knows'), [])
    self.assertEqual(index.lookup('B', 'spouse'), [])

  def test_bad_inputs_do_not_insert_partial_facts(self):
    index = reversal.RelationIndex()
    with self.assertRaises(ValueError):
      index.add('A', 'parent', 'B', 'bad\trole')
    self.assertEqual(index.to_edges(), [])
    with self.assertRaises(ValueError):
      index.answer('Who is A?')


class EvaluationTest(unittest.TestCase):

  def test_paired_outcomes(self):
    probes = [reversal.Probe(name, 'child', name + ' Jr', 'parent')
              for name in ('Lee', 'Jo', 'Mo', 'Ann')]
    answers = {
        "Who is Lee's child?": ['Lee Jr', 'Other'],
        "Who is Lee Jr's parent?": 'Lee',
        "Who is Jo's child?": 'Jo Jr',
        "Who is Mo Jr's parent?": ['Mo'],
        "Who is Ann Jr's parent?": 'Anna',
    }
    counts = reversal.evaluate(probes, lambda q: answers.get(q, []))
    self.assertEqual(counts,
                     dict(both=1, forward_only=1, reverse_only=1, neither=1))


if __name__ == '__main__':
  unittest.main()
