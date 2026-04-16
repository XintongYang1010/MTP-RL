import base64
import json
import pickle
import time
import zlib
from decimal import Decimal
import numpy as np


class Timer:
    def __enter__(self):
        self.t1 = time.time()
        return self

    def __exit__(self, *unuse):
        self.t2 = time.time()
        self.time = round(self.t2 - self.t1, 4)


def extract_code(model_solution: str):
    outputlines = model_solution.split("\n")
    indexlines = [i for i, line in enumerate(outputlines) if "```" in line]
    if len(indexlines) < 2:
        return ""
    return "\n".join(outputlines[indexlines[-2] + 1 : indexlines[-1]])


def load_test_cases(text):
    try:
        return json.loads(text)
    except:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(text.encode("utf-8")))))


def get_stripped_lines(val: str):
    if val is None:
        return []
    val = val.strip()
    return [val_line.strip() for val_line in val.split("\n")]


def convert_line_to_decimals(line: str) -> tuple[bool, list[Decimal]]:
    try:
        decimal_line = [Decimal(elem) for elem in line.split()]
    except:
        return False, []
    return True, decimal_line


def compare_gt_and_stdout(gold, stdout):
    if len(gold) != len(stdout):
        return False
    for idx, (s, g) in enumerate(zip(stdout, gold)):
        if s == g:
            continue
        success, decimal_s = convert_line_to_decimals(s)
        if not success:
            return False
        success, decimal_g = convert_line_to_decimals(g)
        if not success:
            return False
        if decimal_s != decimal_g:
            return False
    return True


def only_int_check(val):
    return isinstance(val, int)


def string_int_check(val):
    return isinstance(val, str) and val.isdigit()


def combined_int_check(val):
    return only_int_check(val) or string_int_check(val)


def compare_list_float_eq(gt: list, out: list):
    try:
        all_ints = all(combined_int_check(e1) and combined_int_check(e2) for e1, e2 in zip(gt, out))
        if not all_ints:
            float_gt = [float(gt) for gt in gt]
            float_out = [float(out) for out in out]
            if float_gt == float_out:
                return True
            all_eq = np.allclose(float_gt, float_out)
            if all_eq:
                return True
    except:
        pass
    return False
