from dataclasses import dataclass
from ..visitor_counts.contracts import Prediction

RISK_MODE = False


@dataclass(frozen=True, slots=True)
class Verification:
    method: str
    parameters: tuple
    size: int
    positives: int | None

    def __post_init__(self):
        if self.size < 0 or self.positives is not None and not 0 <= self.positives <= self.size:
            raise ValueError('校准回查计数失衡')


@dataclass(frozen=True, slots=True)
class Assessment:
    raw: Prediction
    estimate: float
    lower: float | None
    upper: float | None
    uncertain: bool


@dataclass(frozen=True, slots=True)
class CalibrationRow:
    index: int
    predicted: float | None
    observed: float | None
    count: int


@dataclass(frozen=True, slots=True)
class ModelReport:
    status: str
    count: int
    mae: float | None
    error: float | None
    buckets: tuple[CalibrationRow, ...]
    auxiliary: int | float | None


@dataclass(frozen=True, slots=True)
class ReviewRow:
    key: str
    cohort: str
    day: int
    feature_revision: int | None
    outcome_revision: int | None
    outcome_day: int | None
    same_version: bool
    estimate: float | None
    upper: float | None
    outcome: float | None
    status: str
    reason: str

    def __post_init__(self):
        if self.feature_revision is None and self.estimate is not None:
            raise ValueError('缺开场版次的复核行不应携带估计')
        if self.status == '漏报' and (self.outcome is None or self.upper is None or self.outcome <= self.upper):
            raise ValueError('漏报认定要求实绩高于区间上限')

    def evidence(self):
        gap = None if self.estimate is None or self.outcome is None else round(self.outcome - self.estimate, 4)
        return {'单号': self.key, '作业区': self.cohort, '开场日': self.day,
                '特征版次': self.feature_revision, '实绩版次': self.outcome_revision,
                '补报改单同版': self.same_version,
                '估计': None if self.estimate is None else round(self.estimate, 4),
                '区间上限': None if self.upper is None else round(self.upper, 4),
                '实绩': self.outcome, '差额': gap, '实绩确认日': self.outcome_day,
                '判定': self.status, '原因码': self.reason}


@dataclass(frozen=True, slots=True)
class ReviewSheet:
    as_of: int
    rows: tuple[ReviewRow, ...]

    def count(self, status):
        return sum(row.status == status for row in self.rows)
