from dataclasses import dataclass
from decimal import Decimal
from math import prod


@dataclass(frozen=True)
class Measures:
    trust: Decimal
    distrust: Decimal

    def complement(self):
        return Measures(1 - self.trust, 1 - self.distrust)


@dataclass(frozen=True)
class Rule:
    condition: str
    measures: Measures


@dataclass(frozen=True)
class Operand:
    rule_id: str
    negated: bool


OPERATIONS = {"И": min, "ИЛИ": max}


@dataclass(frozen=True)
class Evidence:
    operation: str
    operands: tuple[Operand, Operand]


@dataclass(frozen=True)
class Scenario:
    hypothesis: str
    rules: dict[str, Rule]
    evidence: tuple[Evidence, ...]

    def to_data(self):
        rules = [
            {"id": rule_id, "condition": rule.condition,
             "mb": float(rule.measures.trust), "md": float(rule.measures.distrust)}
            for rule_id, rule in self.rules.items()
        ]
        evidence = []
        for item in self.evidence:
            first, second = item.operands
            evidence.append({
                "first": first.rule_id, "second": second.rule_id,
                "operation": item.operation,
                "not_first": first.negated, "not_second": second.negated,
            })
        return {"hypothesis": self.hypothesis, "rules": rules, "evidence": evidence}


@dataclass(frozen=True)
class EvidenceResult:
    inputs: tuple[Measures, Measures]
    measures: Measures


@dataclass(frozen=True)
class Result:
    evidence: tuple[EvidenceResult, ...]
    measures: Measures

    @property
    def confidence(self):
        return self.measures.trust - self.measures.distrust


def required_text(value, error):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(error)
    return value.strip()


def read_measure(value, name, rule_id):
    if type(value) in (int, float):
        measure = Decimal(str(value))
        if measure.is_finite() and 0 <= measure <= 1:
            return measure
    raise ValueError(f"{rule_id}. {name} должно быть числом от 0 до 1.")


def read_evidence(data, rules, number):
    if not isinstance(data, dict):
        raise ValueError(f"Заполните свидетельство E{number}.")
    operation = data.get("operation")
    if operation not in ("И", "ИЛИ"):
        raise ValueError(f"E{number}. Выберите операцию И или ИЛИ.")
    operands = []
    for field in ("first", "second"):
        rule_id = required_text(data.get(field), f"E{number}. Выберите два правила.")
        if rule_id not in rules:
            raise ValueError(f"E{number}. Правила {rule_id} нет в базе.")
        negated = data.get(f"not_{field}", False)
        if type(negated) is not bool:
            raise ValueError(f"E{number}. Для отрицания ожидается true или false.")
        operands.append(Operand(rule_id, negated))
    return Evidence(operation, (operands[0], operands[1]))


def read_scenario(data):
    if not isinstance(data, dict):
        raise ValueError("Файл должен содержать объект JSON.")
    hypothesis = required_text(data.get("hypothesis"), "Введите гипотезу.")
    raw_rules = data.get("rules")
    if not isinstance(raw_rules, list) or not raw_rules:
        raise ValueError("Добавьте хотя бы одно правило.")
    rules = {}
    for number, row in enumerate(raw_rules, 1):
        if not isinstance(row, dict):
            raise ValueError(f"Заполните строку правила №{number}.")
        rule_id = required_text(row.get("id"), f"Введите код правила в строке №{number}.")
        if rule_id in rules:
            raise ValueError(f"Код правила {rule_id} повторяется.")
        condition = required_text(row.get("condition"), f"Введите условие правила {rule_id}.")
        rules[rule_id] = Rule(condition, Measures(
            read_measure(row.get("mb"), "Доверие", rule_id),
            read_measure(row.get("md"), "Недоверие", rule_id),
        ))
    raw_evidence = data.get("evidence")
    if not isinstance(raw_evidence, list) or len(raw_evidence) not in (1, 2):
        raise ValueError("Задайте одно или два свидетельства.")
    evidence = tuple(read_evidence(item, rules, number)
                     for number, item in enumerate(raw_evidence, 1))
    return Scenario(hypothesis, rules, evidence)


def evaluate(item, rules):
    inputs = []
    for operand in item.operands:
        measures = rules[operand.rule_id].measures
        inputs.append(measures.complement() if operand.negated else measures)
    first, second = inputs
    operation = OPERATIONS[item.operation]
    return EvidenceResult((first, second), Measures(
        operation(first.trust, second.trust),
        operation(first.distrust, second.distrust),
    ))


def calculate(scenario):
    evidence = tuple(evaluate(item, scenario.rules) for item in scenario.evidence)
    # Формула объединения a + b(1 − a) равносильна 1 − (1 − a)(1 − b).
    remaining = [item.measures.complement() for item in evidence]
    measures = Measures(
        1 - prod(item.trust for item in remaining),
        1 - prod(item.distrust for item in remaining),
    )
    return Result(evidence, measures)
