"""Linux worker for task 2800. Restrict the process before importing candidate code."""
import ctypes as ct
import errno
import os
from pathlib import Path
import resource
import sys


def restrict(repo, tmp, readonly=()):
    libc = ct.CDLL(None, use_errno=True)
    sec = ct.CDLL("libseccomp.so.2")
    def checked(result):
        if result < 0:
            raise OSError(ct.get_errno(), "sandbox initialization")
        return result

    abi = checked(libc.syscall(444, 0, 0, 1))
    if abi < 5:
        raise RuntimeError("requires Landlock ABI >=5")
    read = (1 << 2) | (1 << 3)
    all_fs = (1 << 16) - 1
    rules = ct.c_uint64(all_fs)
    fd = checked(libc.syscall(444, ct.byref(rules), ct.sizeof(rules), 0))
    class Beneath(ct.Structure):
        _pack_ = 1
        _fields_ = [("allowed", ct.c_uint64), ("parent", ct.c_int)]
    for path, rights in [(sys.prefix, read), (sys.base_prefix, read), ("/usr/lib", read),
                         (repo, read), (tmp, all_fs & ~1), ("/dev/null", (1 << 2) | (1 << 1)),
                         *((path,read) for path in readonly)]:
        handle = os.open(path, os.O_PATH | os.O_CLOEXEC)
        rule = Beneath(rights, handle)
        checked(libc.syscall(445, fd, 1, ct.byref(rule), 0))
        os.close(handle)
    checked(libc.prctl(38, 1, 0, 0, 0))
    checked(libc.syscall(446, fd, 0))
    os.close(fd)
    sec.seccomp_init.restype = ct.c_void_p
    sec.seccomp_syscall_resolve_name.argtypes = [ct.c_char_p]
    sec.seccomp_rule_add.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_int, ct.c_uint]
    sec.seccomp_load.argtypes = [ct.c_void_p]
    sec.seccomp_release.argtypes = [ct.c_void_p]
    filt = sec.seccomp_init(0x00050000 | errno.EPERM)
    if not filt:
        raise RuntimeError("seccomp initialization failed")
    allowed = """read write close fstat newfstatat statx stat lstat open openat access faccessat faccessat2
        lseek pread64 pwrite64 readv writev fcntl ioctl getcwd chdir getdents64 readlink readlinkat
        mkdir mkdirat unlink unlinkat rmdir rename renameat renameat2 chmod fchmod fchmodat utimensat
        dup dup2 dup3 pipe pipe2 ftruncate fsync fdatasync umask
        mmap mprotect munmap mremap brk madvise futex getrandom getpid getppid gettid getuid geteuid
        getgid getegid uname sysinfo sched_getaffinity clock_gettime gettimeofday clock_nanosleep nanosleep
        rt_sigreturn rt_sigaction rt_sigprocmask sigaltstack getrusage times getrlimit prlimit64 rseq set_robust_list
        poll ppoll select pselect6 epoll_create1 epoll_ctl epoll_wait getitimer setitimer exit exit_group""".split()
    for name in allowed:
        number = sec.seccomp_syscall_resolve_name(name.encode())
        if number >= 0:
            checked(sec.seccomp_rule_add(filt, 0x7fff0000, number, 0))
    # glibc tries clone3 before clone. Allow threads in this worker's address space.
    class ArgCmp(ct.Structure):
        _fields_ = [("arg",ct.c_uint),("op",ct.c_int),("mask",ct.c_uint64),("value",ct.c_uint64)]
    sec.seccomp_rule_add_array.argtypes = [ct.c_void_p,ct.c_uint32,ct.c_int,ct.c_uint,ct.POINTER(ArgCmp)]
    thread = ArgCmp(0,7,0x10000,0x10000)
    checked(sec.seccomp_rule_add_array(filt,0x7fff0000,sec.seccomp_syscall_resolve_name(b"clone"),1,ct.byref(thread)))
    checked(sec.seccomp_rule_add(filt,0x00050000 | errno.ENOSYS,sec.seccomp_syscall_resolve_name(b"clone3"),0))
    checked(sec.seccomp_load(filt))
    sec.seccomp_release(filt)


if __name__ == "__main__":
    repo, tmp = (Path(v).resolve() for v in sys.argv[1:])
    os.chdir(repo)
    resource.setrlimit(resource.RLIMIT_CPU, (20, 22))
    resource.setrlimit(resource.RLIMIT_FSIZE, (8 << 20, 8 << 20))
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    os.environ.update(HOME=str(tmp), TMPDIR=str(tmp), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    restrict(repo, tmp)
    import pytest
    sys.path.insert(0, str(repo / "src"))
    import click
    assert Path(click.__file__).resolve().is_relative_to(repo / "src")
    raise SystemExit(pytest.main(["-q", "-o", "addopts=", "-p", "no:cacheprovider", "--color=no",
                                 "tests/test_shell_completion.py", "tests/test_context.py"]))
