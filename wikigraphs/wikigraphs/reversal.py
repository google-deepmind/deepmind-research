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
"""Role-aware lookup and paired reversal probes for WikiGraphs edges."""

import re
from typing import (Callable, Iterable, List, Mapping, NamedTuple, Optional,
                    Tuple)


def _field(value: str) -> str:
  if not value.strip() or any(c in value for c in '\t\r\n'):
    raise ValueError('Expected a nonempty single-line edge field')
  return value


class RelationIndex:
  """Indexes (owner, role) -> people, retaining all distinct answers."""

  def __init__(self):
    self._answers = {}

  def add(self, owner: str, role: str, person: str,
          inverse: Optional[str] = None):
    """Record that person is owner's role, optionally with owner's role too."""
    key = (_field(owner), _field(role))
    _field(person)
    if inverse is not None:
      _field(inverse)
    self._answers.setdefault(key, set()).add(person)
    if inverse is not None:
      self._answers.setdefault((person, inverse), set()).add(owner)

  @classmethod
  def from_edges(cls, edges: Iterable[str],
                 roles: Mapping[str, Tuple[str, str]]) -> 'RelationIndex':
    """Project typed WikiGraphs edges onto forward and reverse query roles.

    Each mapping entry specifies (target's role, source's role) for one
    predicate. Unmapped edges retain their original direction and predicate.
    """
    index = cls()
    for edge in edges:
      source, predicate, target = edge.rstrip('\r\n').split('\t')
      if _field(predicate) in roles:
        forward, reverse = roles[predicate]
        index.add(source, forward, target, reverse)
      else:
        index.add(source, predicate, target)
    return index

  def to_edges(self) -> List[str]:
    """Return projected edges for paired_dataset.Graph.from_edges."""
    return [f'{owner}\t{role}\t{person}'
            for (owner, role), people in self._answers.items()
            for person in sorted(people)]

  def lookup(self, owner: str, role: str) -> List[str]:
    """Look up exact graph labels without merging case-sensitive IDs."""
    return sorted(self._answers.get((owner, role), ()))

  def answer(self, question: str) -> List[str]:
    """Answer English possessive questions with lower-case role labels."""
    match = re.fullmatch(r"Who is (.+)(?:['’]s|(?<=s)['’]) (.+)\?",
                         question.strip(), re.I)
    if not match:
      raise ValueError("Expected a question like Who is Alex's parent?")
    owner, role = match.groups()
    return self.lookup(owner, role.lower())


class Probe(NamedTuple):
  """One fact with both endpoint roles known."""
  owner: str
  role: str
  person: str
  inverse: str

  def questions(self) -> Tuple[str, str]:
    def question(name, role):
      suffix = "'" if name.lower().endswith('s') else "'s"
      return f"Who is {name}{suffix} {role}?"

    return question(self.owner, self.role), question(self.person, self.inverse)


def evaluate(probes: Iterable[Probe],
             answer: Callable[[str], Iterable[str]]) -> Mapping[str, int]:
  """Count paired outcomes using a fresh, independent answer per question.

  The callback returns a name or a collection of names. A hit retrieves
  the expected endpoint, allowing multiple valid answers for the same role.
  """
  def hit(question, expected):
    result = answer(question)
    if isinstance(result, str):
      return result == expected
    return expected in result

  counts = dict(both=0, forward_only=0, reverse_only=0, neither=0)
  for probe in probes:
    forward, reverse = probe.questions()
    found_forward = hit(forward, probe.person)
    found_reverse = hit(reverse, probe.owner)
    if found_forward and found_reverse:
      counts['both'] += 1
    elif found_forward:
      counts['forward_only'] += 1
    elif found_reverse:
      counts['reverse_only'] += 1
    else:
      counts['neither'] += 1
  return counts
