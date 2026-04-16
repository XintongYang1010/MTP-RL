import ast
import faulthandler
import multiprocessing
import platform
import signal
import sys
import traceback
from dataclasses import dataclass
from io import StringIO
from types import ModuleType
from typing import Optional, Union
import tempfile


@dataclass
class CodeToolOutput:
    name: str = None
    output: Union[str, list, dict] = None
    stdout: str = None  # Standard output
    stderr: str = None  # Standard error
    error: Optional[str] = None


BASE_IMPORTS = """from itertools import accumulate, chain, combinations, count, permutations, product, groupby, islice, repeat
from copy import deepcopy
from string import ascii_lowercase, ascii_uppercase
from math import floor, log2, log10, sqrt, comb, gcd, ceil, inf, isqrt, factorial, atan2, pi
from collections import defaultdict, deque, Counter
from bisect import bisect, bisect_left, bisect_right, insort
from heapq import heappush, heappop, heapify, merge, nlargest, nsmallest, heapreplace
from functools import reduce, cache, lru_cache, cmp_to_key, reduce
from random import randrange, shuffle
from operator import itemgetter, sub, xor, or_
from re import search as re_search  # Assuming 're' refers to a regex search
from os.path import commonprefix
from typing import List, Tuple, Dict, Set, Optional, Union, Any, Callable, Iterable, Iterator, Generator, Deque
import copy
import string
import math
import collections
import bisect
import heapq
import functools
import random
import itertools
import operator
import re
import datetime
from time import time
from math import log, prod  # 'log' and 'prod' are functions in the math module
from collections import deque, defaultdict, Counter, OrderedDict
from itertools import accumulate, permutations, combinations, product, groupby, islice, chain, repeat, zip_longest, cycle, pairwise
from functools import lru_cache, reduce, partial
from operator import iand
import sys
import io, os
sys.setrecursionlimit(6*10**4)
"""


class Capturing(list):
    def __enter__(self):
        self._stdout = sys.stdout
        sys.stdout = self._stringio = StringIO()
        # Make closing the StringIO a no-op
        self._stringio.close = lambda x: 1
        return self

    def __exit__(self, *args):
        self.append(self._stringio.getvalue())
        del self._stringio  # free up some memory
        sys.stdout = self._stdout


def clean_if_name(code: str) -> str:
    try:
        astree = ast.parse(code)
        last_block = astree.body[-1]
        if isinstance(last_block, ast.If):
            condition = last_block.test
            if ast.unparse(condition).strip() == "__name__ == '__main__'":
                code = ast.unparse(astree.body[:-1]) + "\n" + ast.unparse(last_block.body)  # type: ignore
    except:
        pass
    return code


def compile_code(code: str, timeout: int):
    signal.alarm(timeout)
    try:
        tmp_sol = ModuleType("tmp_sol", "")
        exec(code, tmp_sol.__dict__)
        if "class Solution" in code:
            # leetcode wraps solutions in `Solution`
            # this is a hack to check if it is leetcode solution or not
            # currently livecodebench only supports LeetCode but
            # else condition allows future extensibility to other platforms
            compiled_sol = tmp_sol.Solution()
        else:
            # do nothing in the other case since function is accesible
            compiled_sol = tmp_sol

        assert compiled_sol is not None
    finally:
        signal.alarm(0)

    return compiled_sol


def get_function(compiled_sol, fn_name: str):  # type: ignore
    try:
        assert hasattr(compiled_sol, fn_name)
        return getattr(compiled_sol, fn_name)
    except Exception as e:
        return


def make_function(code: str) -> str:
    try:
        import_stmts = []
        all_other_stmts = []
        astree = ast.parse(code)
        for stmt in astree.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                import_stmts.append(stmt)
            else:
                all_other_stmts.append(stmt)

        function_ast = ast.FunctionDef(
            name="wrapped_function",
            args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
            body=all_other_stmts,
            decorator_list=[],
            lineno=-1,
        )
        main_code = (
            BASE_IMPORTS
            + "\n"
            + ast.unparse(import_stmts)  # type: ignore
            + "\n"
            + ast.unparse(function_ast)  # type: ignore
        )
        return main_code
    except Exception as e:
        return code


def restore_protected_funcs(disabled_funcs):
    for obj, name, func in disabled_funcs:
        setattr(obj, name, func)


def reliability_guard(maximum_memory_bytes=None, temp_dir=None):

    if maximum_memory_bytes is not None:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (maximum_memory_bytes, maximum_memory_bytes))
        resource.setrlimit(resource.RLIMIT_DATA, (maximum_memory_bytes, maximum_memory_bytes))
        if not platform.uname().system == "Darwin":
            resource.setrlimit(resource.RLIMIT_STACK, (maximum_memory_bytes, maximum_memory_bytes))

    faulthandler.disable()

    disabled_funcs = []

    def _disable(obj, name):
        if hasattr(obj, name):
            disabled_funcs.append((obj, name, getattr(obj, name)))
            setattr(obj, name, None)

    import builtins, os, shutil, subprocess

    if temp_dir is not None:
        os.chdir(temp_dir)

    # _disable(builtins, "exit")
    _disable(builtins, "quit")
    os.environ["OMP_NUM_THREADS"] = "1"

    _disable(os, "kill")
    _disable(os, "system")
    _disable(os, "putenv")
    _disable(os, "remove")
    _disable(os, "removedirs")
    _disable(os, "rmdir")
    _disable(os, "fchdir")
    _disable(os, "setuid")
    _disable(os, "fork")
    _disable(os, "rename")
    _disable(os, "renames")
    _disable(os, "truncate")
    _disable(os, "replace")
    _disable(os, "unlink")
    _disable(os, "fchmod")
    _disable(os, "fchown")
    _disable(os, "chmod")
    _disable(os, "chown")
    _disable(os, "chroot")
    _disable(os, "lchflags")
    _disable(os, "lchmod")
    _disable(os, "lchown")
    # _disable(os, "getcwd") # 不再禁止getcwd
    _disable(os, "chdir")

    _disable(shutil, "rmtree")
    _disable(shutil, "move")
    _disable(shutil, "chown")

    _disable(subprocess, "Popen")

    import sys

    sys.modules["ipdb"] = None
    sys.modules["joblib"] = None
    sys.modules["resource"] = None
    sys.modules["psutil"] = None
    sys.modules["tkinter"] = None
    return disabled_funcs


class TimeoutException(Exception):
    pass


def timeout_handler(signum, frame):
    print("timeout occured: alarm went off")
    raise TimeoutException


def python_sandbox(code, stdin, callback, timeout):
    """
    Execute Python code in a sandboxed environment with timeout protection.

    This function runs the provided code in a separate process with safety measures
    to prevent harmful operations and ensure termination after the specified timeout.

    Args:
        code (str): Python code to execute
        timeout (int): Maximum execution time in seconds
        callback (dict): callback function name and inputs
    Returns:
        tuple: (stdout, stderr, result) containing the execution output and result
    """

    def ensure_return_value(code):
        """
        Ensures the code has a return statement for the last expression.
        Only converts the last statement to a return statement if it's an expression.

        Args:
            code (str): Python code to process

        Returns:
            str: Modified code with return statement if needed
        """
        if not code.strip():
            return code

        try:
            # Parse the code
            tree = ast.parse(code)
            body = tree.body

            # If the last element is an expression, convert it to a return statement
            if body and isinstance(body[-1], ast.Expr):
                value = body[-1].value
                body[-1] = ast.Return(value=value)

                # Preserve the line numbers and column offsets for better error messages
                ast.fix_missing_locations(tree)

            # Unparse the modified AST back to code
            return ast.unparse(tree)
        except SyntaxError:
            # If the code has syntax errors, return the original code
            return code
        except Exception as e:
            # Log other unexpected errors but return the original code
            print(f"Warning: Could not process code: {e}")
            return code

    # Preprocess the code to ensure the last expression is returned
    code = ensure_return_value(code)

    def execute_code(code, stdin, timeout):
        """
        Execute the provided code with safety measures and timeout handling.

        Args:
            code (str): Python code to execute
            timeout (int): Maximum execution time in seconds

        Returns:
            tuple: (stdout, stderr, result) containing execution output and result
        """
        signal.signal(signal.SIGALRM, timeout_handler)
        stdout, stderr, result = None, None, None
        # Disable functionalities that can make destructive changes to the test.
        with tempfile.TemporaryDirectory() as tmpdir:
            # disabled_funcs = reliability_guard(2**30, temp_dir=tmpdir)
            disabled_funcs = reliability_guard(None, temp_dir=tmpdir)
            signal.alarm(timeout)

            _orig_stdin, sys.stdin = sys.stdin, StringIO(stdin)
            try:
                code = clean_if_name(code)
                ## we wrap the given code inside another function
                code = make_function(code)
                compiled_sol = compile_code(code, timeout)
                if compiled_sol is None:
                    stderr = "Failed to compile code"
                    return stdout, stderr, result
                method = get_function(compiled_sol, "wrapped_function")
                if method is None:
                    stderr = "Failed to get function 'wrapped_function'"
                    return stdout, stderr, result
                signal.alarm(timeout)
                faulthandler.enable()
                signal.alarm(timeout)
                with Capturing() as captured_output:
                    try:
                        try:
                            result = method()
                        except SystemExit as e:
                            stderr = f"SystemExit: {e}"
                        finally:
                            pass
                        # reset the alarm
                        signal.alarm(0)
                    except Exception as e:
                        signal.alarm(0)
                        if "timeoutexception" in repr(e).lower():
                            stderr = f"Time Limit Exceeded."
                        else:
                            stderr = traceback.format_exc()
                    finally:
                        signal.alarm(0)
                        faulthandler.disable()
                        sys.stdin = _orig_stdin

                stdout = captured_output[0] if captured_output else ""
                return stdout, stderr, result
            except Exception as e:
                return stdout, stderr, result
            finally:
                signal.alarm(0)
                restore_protected_funcs(disabled_funcs)

    def execute_code_with_callback(code, stdin, callback, timeout):
        signal.signal(signal.SIGALRM, timeout_handler)
        stdout, stderr, result = None, None, None
        with tempfile.TemporaryDirectory() as tmpdir:
            # protected_funcs = reliability_guard(2**30, temp_dir=tmpdir)
            protected_funcs = reliability_guard(None, temp_dir=tmpdir)

            signal.alarm(timeout)

            _orig_stdin, sys.stdin = sys.stdin, StringIO(stdin)
            try:
                code = BASE_IMPORTS + "\n\n" + code
                compiled_sol = compile_code(code, timeout)
                if compiled_sol is None:
                    stderr = "Failed to compile code"
                    return stdout, stderr, result
                method = get_function(compiled_sol, callback["func_name"])
                if method is None:
                    stderr = "Failed to get function 'wrapped_function'"
                    return stdout, stderr, result
                signal.alarm(timeout)
                faulthandler.enable()
                signal.alarm(timeout)
                with Capturing() as captured_output:
                    try:
                        try:
                            result = method(*callback["inputs"])
                        except SystemExit as e:
                            stderr = f"SystemExit: {e}"
                        finally:
                            pass
                        # reset the alarm
                        signal.alarm(0)
                    except Exception as e:
                        signal.alarm(0)
                        if "timeoutexception" in repr(e).lower():
                            stderr = f"Time Limit Exceeded."
                        else:
                            stderr = traceback.format_exc()
                    finally:
                        signal.alarm(0)
                        faulthandler.disable()
                        sys.stdin = _orig_stdin

                stdout = captured_output[0] if captured_output else ""
                return stdout, stderr, result
            except Exception as e:
                return stdout, stderr, result
            finally:
                signal.alarm(0)
                restore_protected_funcs(protected_funcs)

    # Use multiprocessing to isolate code execution in a separate process
    manager = multiprocessing.Manager()
    # result = manager.Queue()
    result = manager.list()
    # result = multiprocessing.Queue()

    def _wrapper_exec_fn(sample, stdin, callback, timeout):
        """Helper function to execute code and put results in the queue"""
        if callback:
            res = execute_code_with_callback(sample, stdin, callback, timeout=timeout)
        else:
            res = execute_code(sample, stdin, timeout=timeout)
        # result.put(res)
        result.append(res)

    # Create and start the process
    p = multiprocessing.Process(
        target=_wrapper_exec_fn,
        args=(code, stdin, callback, timeout),
    )
    p.start()

    # Wait for the process to complete with additional buffer time
    p.join(timeout=(timeout + 1) + 5)

    if p.is_alive():
        p.kill()
    # manager.shutdown()
    if result:
        return result[0]
    else:
        return None, "No result", None

    # try:
    #     # Get the result from the queue
    #     res = result.get(timeout=1)
    #     return res
    # except queue.Empty:
    #     # Return timeout message if no result is available
    #     return "Timeout"
    # finally:
    #     # Ensure the process is terminated if still running
    #     if p.is_alive():
    #         p.terminate()
    #         p.join(timeout=1)
    #         if p.is_alive():
    #             p.kill()
    #     manager.shutdown()


class LCBPythonInterpreter:

    def __init__(self):
        """Initialize the Python interpreter tool with appropriate settings."""
        self.name = "python"
        self.description = "Execute python code in the same environment as the LiveCodeBench benchmark."
        self.n_sandboxes = -1

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, code: str, stdin: str = "", callback=None, timeout: int = 5) -> CodeToolOutput:
        try:
            stdout, stderr, result = python_sandbox(code, stdin, callback, timeout=timeout)
            return CodeToolOutput(name=self.name, stdout=stdout, stderr=stderr, output=result)
        except Exception as e:
            return CodeToolOutput(
                name=self.name,
                error=f"Sandbox Error: {type(e).__name__} - {str(e)}",
            )
