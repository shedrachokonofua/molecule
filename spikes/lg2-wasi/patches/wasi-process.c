/*
 * molecule: libgit2's process API on WASI, which cannot spawn processes.
 * Only SSH-exec transport and credential helpers use it; every entry point
 * reports "unsupported" through libgit2's normal error path.
 */
#include "git2_util.h"
#include "process.h"

struct git_process {
	int unused;
};

static int unsupported(void)
{
	git_error_set(GIT_ERROR_OS, "processes are not supported on WASI");
	return -1;
}

int git_process_new(git_process **out, const char **args, size_t args_len,
	const char **env, size_t env_len, git_process_options *opts)
{
	GIT_UNUSED(args); GIT_UNUSED(args_len); GIT_UNUSED(env);
	GIT_UNUSED(env_len); GIT_UNUSED(opts);
	*out = NULL;
	return unsupported();
}

int git_process_new_from_cmdline(git_process **out, const char *cmdline,
	const char **env, size_t env_len, git_process_options *opts)
{
	GIT_UNUSED(cmdline); GIT_UNUSED(env); GIT_UNUSED(env_len); GIT_UNUSED(opts);
	*out = NULL;
	return unsupported();
}

int git_process_start(git_process *process) { GIT_UNUSED(process); return unsupported(); }
int git_process_id(p_pid_t *out, git_process *process) { GIT_UNUSED(out); GIT_UNUSED(process); return unsupported(); }
ssize_t git_process_read(git_process *process, void *buf, size_t count) { GIT_UNUSED(process); GIT_UNUSED(buf); GIT_UNUSED(count); return unsupported(); }
ssize_t git_process_read_err(git_process *process, void *buf, size_t count) { GIT_UNUSED(process); GIT_UNUSED(buf); GIT_UNUSED(count); return unsupported(); }
ssize_t git_process_write(git_process *process, const void *buf, size_t count) { GIT_UNUSED(process); GIT_UNUSED(buf); GIT_UNUSED(count); return unsupported(); }
int git_process_wait(git_process_result *result, git_process *process) { GIT_UNUSED(result); GIT_UNUSED(process); return unsupported(); }
int git_process_close_in(git_process *process) { GIT_UNUSED(process); return 0; }
int git_process_close_out(git_process *process) { GIT_UNUSED(process); return 0; }
int git_process_close_err(git_process *process) { GIT_UNUSED(process); return 0; }
int git_process_close(git_process *process) { GIT_UNUSED(process); return 0; }

int git_process_result_msg(git_str *msg, git_process_result *result)
{
	GIT_UNUSED(result);
	return git_str_puts(msg, "processes are not supported on WASI");
}

void git_process_free(git_process *process) { GIT_UNUSED(process); }

/*
 * wasi-libc declares these but a WASI instance has no users, sessions or
 * process groups. libgit2 only mixes them into its PRNG seed and compares
 * file ownership with the effective uid; one fixed identity is correct here.
 */
#include <sys/types.h>

uid_t getuid(void) { return 0; }
uid_t geteuid(void) { return 0; }
gid_t getgid(void) { return 0; }
pid_t getppid(void) { return 1; }
pid_t getpgid(pid_t pid) { GIT_UNUSED(pid); return 1; }
pid_t getsid(pid_t pid) { GIT_UNUSED(pid); return 1; }
