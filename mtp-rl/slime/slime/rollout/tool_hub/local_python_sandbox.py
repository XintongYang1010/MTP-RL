import ast
import faulthandler
import multiprocessing
import signal
import traceback
import sys
from io import StringIO
from types import ModuleType
import platform
from dataclasses import dataclass, asdict
from typing import Optional, Union
import linecache
import textwrap
from functools import partial
import os
import tempfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


@dataclass
class CodeToolOutput:
    name: str = None
    output: Union[str, list, dict] = None
    stdout: str = None  # Standard output
    stderr: str = None  # Standard error
    error: Optional[str] = None
    meta: Optional[str] = None

    def dict(self):
        return asdict(self)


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


def format_user_traceback(exc: BaseException, filename="solution.py") -> str:
    if isinstance(exc, SyntaxError):
        # exc.filename 可能是“解决方案.py”，也可能是 None
        fname = filename if exc.filename is None else exc.filename
        parts = [f'  File "{fname}", line {exc.lineno}']

        if exc.text:  # 源码行
            parts.append(f"    {exc.text.rstrip()}")
            if exc.offset:
                # 给出一个 ^ 指向具体列
                parts.append("    " + " " * (exc.offset - 1) + "^")

        parts.append(f"{exc.__class__.__name__}: {exc.msg}")
        return "\n".join(parts)

    tb_lines = []
    tb = exc.__traceback__
    while tb:
        frame = tb.tb_frame
        code = frame.f_code
        if code.co_filename == filename:
            lineno = tb.tb_lineno
            line = linecache.getline(filename, lineno).rstrip()
            tb_lines.append(f'  File "{filename}", line {lineno}, in {code.co_name}')
            tb_lines.append(f"    {line}")
        tb = tb.tb_next

    tb_lines.append(f"{exc.__class__.__name__}: {exc}")
    return "\n".join(tb_lines)


def compile_code(code: str, timeout: int, filename: str = "solution.py"):
    """
    把用户代码编译成 code object，并且把源码塞进 linecache，
    这样 traceback 才能打印出具体的出错行。
    """
    signal.alarm(timeout)
    try:
        compiled = compile(code, filename, "exec")
        linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)
        tmp_sol = ModuleType("tmp_sol")
        exec(compiled, tmp_sol.__dict__)

        compiled_sol = tmp_sol.Solution() if "class Solution" in code else tmp_sol

        assert compiled_sol is not None
        return compiled_sol
    except Exception as e:
        raise e
    finally:
        signal.alarm(0)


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
            ast.unparse(import_stmts)  # type: ignore
            + "\n"
            + ast.unparse(function_ast)  # type: ignore
        )
        return main_code
    except:
        return code


def restore_protected_funcs(protected_funcs):
    for obj, name, func in protected_funcs:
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


def timeout_handler(signum, frame, timeout=5):
    # print("timeout occured: alarm went off")
    raise TimeoutException(f"Timeout occured: alarm went off, timeout: {timeout}s")


def lcb_sandbox(code, stdin, callback, timeout):
    def ensure_return_value(code):
        if not code.strip():
            return code

        try:
            # Parse the code
            tree = ast.parse(code)
            body = tree.body

            if body and isinstance(body[-1], ast.Expr):
                value = body[-1].value
                body[-1] = ast.Return(value=value)

                ast.fix_missing_locations(tree)

            return ast.unparse(tree)
        except SyntaxError:
            return code
        except Exception as e:
            print(f"Warning: Could not process code: {e}")
            return code

    def execute_code(code: str, stdin: str, callback: dict, timeout: int):
        """
        Execute the provided code with safety measures and timeout handling.

        Args:
            code (str): Python code to execute
            timeout (int): Maximum execution time in seconds

        Returns:
            tuple: (stdout, stderr, result) containing execution output and result
        """
        signal.signal(signal.SIGALRM, partial(timeout_handler, timeout=timeout))
        stdout, stderr, result = None, None, None

        with tempfile.TemporaryDirectory() as temp_dir:
            disabled_funcs = reliability_guard(4 * 2**30, temp_dir=temp_dir)
            signal.alarm(timeout)

            _orig_stdin, sys.stdin = sys.stdin, StringIO(stdin)
            try:
                if callback:
                    func_name = callback["func_name"]
                    new_func_name = find_entry_func(code, func_name)
                    callback["func_name"] = new_func_name
                else:
                    code = clean_if_name(code)
                    code = make_function(code)

                try:
                    compiled_sol = compile_code(code, timeout)
                except Exception as e:
                    stderr = format_user_traceback(e)
                    return None, stderr, None

                if compiled_sol is None:
                    stderr = "Code compilation failed and no exception was caught to handle compilation errors"
                    return None, stderr, None

                method = (
                    get_function(compiled_sol, callback["func_name"])
                    if callback
                    else get_function(compiled_sol, "wrapped_function")
                )
                if method is None:
                    func_name = callback["func_name"] if callback else "wrapped_function"
                    stderr = f'Traceback (most recent call last):\n File "sandbox", line 1, in <module>\nNameError: name "{func_name}" is not defined'
                    return None, stderr, None

                signal.alarm(timeout)
                faulthandler.enable()
                signal.alarm(timeout)
                with Capturing() as captured_output:
                    try:
                        try:
                            result = method(*callback["inputs"]) if callback else method()
                        except SystemExit as e:
                            stderr = format_user_traceback(e)
                        finally:
                            pass

                        signal.alarm(0)
                    except Exception as e:
                        signal.alarm(0)
                        stderr = format_user_traceback(e)
                    finally:
                        signal.alarm(0)
                        faulthandler.disable()
                        sys.stdin = _orig_stdin

                stdout = captured_output[0] if captured_output else ""
                return stdout, stderr, result
            except Exception as e:
                stderr = traceback.format_exc()
                return stdout, stderr, result
            finally:
                signal.alarm(0)
                restore_protected_funcs(disabled_funcs)

    code = ensure_return_value(code)
    manager = multiprocessing.Manager()
    # result = manager.Queue()
    result = manager.list()

    def _wrapper_exec_fn(sample, stdin, callback, timeout):
        res = execute_code(sample, stdin, callback, timeout=timeout)
        # result.put(res)
        result.append(res)

    p = multiprocessing.Process(
        target=_wrapper_exec_fn,
        args=(code, stdin, callback, timeout),
    )
    p.start()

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
    #     return None, "Timeout: Result retrieval timeout occurred", None
    # finally:
    #     # Ensure the process is terminated if still running
    #     if p.is_alive():
    #         p.terminate()
    #         p.join(timeout=1)
    #         if p.is_alive():
    #             p.kill()
    #     manager.shutdown()


def edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            ins = cur[j - 1] + 1
            dele = prev[j] + 1
            repl = prev[j - 1] + (ca != cb)
            cur.append(min(ins, dele, repl))
        prev = cur
    return prev[-1]


def find_entry_func(code: str, func_name: str) -> str:
    if "class Solution" in code:
        return func_name

    try:
        tree = ast.parse(textwrap.dedent(code))
        top_defs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
        if func_name in top_defs:
            return func_name

        called = set()

        class _CallVisitor(ast.NodeVisitor):
            def visit_Call(self, node):
                if isinstance(node.func, ast.Name):
                    called.add(node.func.id)
                self.generic_visit(node)

        _CallVisitor().visit(tree)

        not_called_funcs = [func for func in top_defs if func not in called]
        sim_funcs = []
        for func_name in not_called_funcs:
            sim_funcs.append((func_name, edit_distance(func_name, func_name)))
        sim_funcs.sort(key=lambda x: x[1])
        return sim_funcs[0][0]
    except:
        return func_name


class PythonInterpreter:

    def __init__(self):
        """Initialize the Python interpreter tool with appropriate settings."""
        self.name = "python"
        self.description = "Execute python code in the same environment as the LiveCodeBench benchmark."
        self.n_sandboxes = -1

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, code: str, stdin: str = "", callback=None, timeout: int = 5) -> CodeToolOutput:
        try:
            stdout, stderr, result = lcb_sandbox(code, stdin, callback, timeout=timeout)
            return CodeToolOutput(name=self.name, stdout=stdout, stderr=stderr, output=result)
        except Exception as e:
            return CodeToolOutput(
                name=self.name,
                error=f"Sandbox Error: {type(e).__name__} - {str(e)}",
            )
