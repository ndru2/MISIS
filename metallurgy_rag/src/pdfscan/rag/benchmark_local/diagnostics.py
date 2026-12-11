"""Conservative mechanical checks. Coverage is not semantic answer correctness."""
from __future__ import annotations
import re


QUANTITIES = re.compile(
    r'(?<![\w.])(?P<a>\d+(?:[.,]\d+)?)(?:\s*[–—-]\s*(?P<b>\d+(?:[.,]\d+)?))?\s*(?P<u>°\s*[CС]|[Мкм]?Па|кг|мг|кДж|Дж|кВт|Вт|мм|см|мкм|%|лет\b|год[а-я]*)')


# Two source-checked calculations in the original set. Broad numeric labels are not used.
# 0089 original reference gives operands but omits the requested ratio; retained unchanged.
CALCULATIONS = {
    'MET-RU-0089': {'expression': '13 / 1.5', 'result': 13/1.5, 'tolerance': .05,
        'unit': 'times', 'source_operands': ['1,5', '13'], 'reference_incomplete': True},
    'MET-RU-0796': {'expression': '82.77 - 78.27', 'result': 4.5, 'tolerance': .01,
        'unit': 'percentage_points', 'source_operands': ['78,27', '82,77'], 'reference_incomplete': False}}


def quantities(text):
    def number(x): return round(float(x.replace(',', '.')), 8)
    def unit(x): return x.replace(' ', '').replace('С', 'C')
    return {(number(m['a']), number(m['b']) if m['b'] else None, unit(m['u'])) for m in QUANTITIES.finditer(text)}


def clear_refusal(text):
    """Conservative explicit refusal: not every negative answer is an abstention."""
    if len(text) > 250 or re.search(r'\d|\[E\d+\]', text):
        return False
    return bool(re.search(r'недостаточно (?:данных|информации)|нет (?:точн\w*\s+)?(?:ответа|информации|данных|температур)|'
                         r'не (?:указан|приведен|приведён|содержится)|невозможно (?:определить|установить)', text, re.I))


def mechanical(case, answer, evidence_count):
    required = quantities(case['reference_answer'])
    found = quantities(answer)
    citations = [int(i) for i in re.findall(r'\[E(\d+)\]', answer)]
    result = {'reference_quantity_coverage': len(required & found)/len(required) if required else None,
              'invalid_citation_count': sum(i < 1 or i > evidence_count for i in citations),
              'calculation_verified': None}
    calc = CALCULATIONS.get(case['id'])
    if calc:
        # Require the value in the requested result unit, not merely either source operand.
        values = [float(x.replace(',', '.')) for x in re.findall(r'(?<!\w)\d+(?:[.,]\d+)?', answer)]
        has_unit = bool(re.search(r'раз|крат', answer, re.I)) if calc['unit'] == 'times' else bool(re.search(r'процентн\w*\s+пункт|п\.?\s*п\.?', answer, re.I))
        result['calculation_verified'] = has_unit and any(abs(v-calc['result']) <= calc['tolerance'] for v in values)
        result['calculation_reference_incomplete'] = calc['reference_incomplete']
    if 'calculation_gold' in case:
        from .numeric_audit import calculation_audit
        result['calculation_verified'] = calculation_audit(case, answer)['verified']
    return result
