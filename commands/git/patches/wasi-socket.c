/* molecule-wasi-socket: remote networking is supplied only by the host. */
#include "common.h"
#include "streams/socket.h"

int git_socket_stream_global_init(void)
{
	return 0;
}

int git_socket_stream_new(git_stream **out, const char *host, const char *port)
{
	GIT_UNUSED(host);
	GIT_UNUSED(port);
	*out = NULL;
	git_error_set(GIT_ERROR_NET, "socket streams are unsupported on WASI");
	return -1;
}
