// src/server/connection_aware_server.h — let handlers notice a client leaving
#pragma once
#include <httplib.h>
#include <string>

namespace fish {

// httplib handlers cannot reach their socket. This server remembers it so that
// a long-running handler can tell whether anyone is still waiting.
class ConnectionAwareServer : public httplib::Server {
public:
    // About the request handled on the calling thread; true outside a handler.
    // A client that closed only its sending side also counts as gone.
    static bool client_connected() {
        const socket_t sock = current_socket();
        return sock == INVALID_SOCKET || httplib::detail::is_socket_alive(sock);
    }

private:
    static socket_t& current_socket() {
        thread_local socket_t sock = INVALID_SOCKET;
        return sock;
    }

    // httplib::Server::process_and_close_socket (v0.18.1) plus the bookkeeping.
    bool process_and_close_socket(socket_t sock) override {
        namespace detail = httplib::detail;
        std::string remote_addr;
        int remote_port = 0;
        detail::get_remote_ip_and_port(sock, remote_addr, remote_port);
        std::string local_addr;
        int local_port = 0;
        detail::get_local_ip_and_port(sock, local_addr, local_port);

        current_socket() = sock;
        const bool ret = detail::process_server_socket(
            svr_sock_, sock, keep_alive_max_count_, keep_alive_timeout_sec_,
            read_timeout_sec_, read_timeout_usec_, write_timeout_sec_,
            write_timeout_usec_,
            [&](httplib::Stream& strm, bool close_connection, bool& connection_closed) {
                return process_request(strm, remote_addr, remote_port, local_addr,
                                       local_port, close_connection, connection_closed,
                                       nullptr);
            });
        current_socket() = INVALID_SOCKET;

        detail::shutdown_socket(sock);
        detail::close_socket(sock);
        return ret;
    }
};

}  // namespace fish
