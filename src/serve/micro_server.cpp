#include "openkl/serve/micro_server.hpp"
#include <sys/types.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <fcntl.h>
#include <cstring>
#include <iostream>
#include <sstream>
#include <vector>

#if defined(__APPLE__)
#include <sys/event.h>
#include <sys/time.h>
#else
#include <poll.h>
#endif

namespace openkl {
namespace serve {

MicroServer::MicroServer(const ServerConfig& config)
    : config_(config) {}

MicroServer::~MicroServer() {
    stop();
}

void MicroServer::set_handler(PredictHandler handler) {
    handler_ = std::move(handler);
}

void MicroServer::set_batch_handler(BatchPredictHandler handler) {
    batch_handler_ = std::move(handler);
}

bool MicroServer::start() {
    if (is_running_.load()) return true;

    server_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd_ < 0) return false;

    int opt = 1;
    ::setsockopt(server_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    // Non-blocking socket
    int flags = ::fcntl(server_fd_, F_GETFL, 0);
    ::fcntl(server_fd_, F_SETFL, flags | O_NONBLOCK);

    struct sockaddr_in addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(config_.port));
    ::inet_pton(AF_INET, config_.host.c_str(), &addr.sin_addr);

    if (::bind(server_fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(server_fd_);
        server_fd_ = -1;
        return false;
    }

    if (::listen(server_fd_, config_.max_connections) < 0) {
        ::close(server_fd_);
        server_fd_ = -1;
        return false;
    }

#if defined(__APPLE__)
    kq_ = ::kqueue();
    if (kq_ < 0) {
        ::close(server_fd_);
        server_fd_ = -1;
        return false;
    }

    struct kevent change;
    EV_SET(&change, server_fd_, EVFILT_READ, EV_ADD | EV_ENABLE, 0, 0, nullptr);
    ::kevent(kq_, &change, 1, nullptr, 0, nullptr);
#endif

    is_running_.store(true);
    start_time_ = std::chrono::high_resolution_clock::now();
    server_thread_ = std::make_unique<std::thread>(&MicroServer::event_loop, this);
    return true;
}

void MicroServer::stop() {
    if (!is_running_.load()) return;
    is_running_.store(false);

#if defined(__APPLE__)
    if (kq_ >= 0) {
        ::close(kq_);
        kq_ = -1;
    }
#endif

    if (server_fd_ >= 0) {
        ::close(server_fd_);
        server_fd_ = -1;
    }

    if (server_thread_ && server_thread_->joinable()) {
        server_thread_->join();
        server_thread_.reset();
    }
}

HttpResponse MicroServer::process_request(const HttpRequest& req) {
    auto t0 = std::chrono::high_resolution_clock::now();
    HttpResponse res;

    if (req.method == "GET" && (req.path == "/health" || req.path == "/")) {
        res.status_code = 200;
        res.content_type = "application/json";
        res.body = "{\"status\":\"healthy\",\"engine\":\"openkl-microserver\"}";
    } else if (req.method == "POST" && (req.path == "/predict" || req.path == "/infer")) {
        std::vector<float> input_floats;

        if (req.content_type.find("octet-stream") != std::string::npos && !req.tensor_payload.empty()) {
            input_floats = req.tensor_payload;
        } else if (!req.tensor_payload.empty()) {
            input_floats = req.tensor_payload;
        } else if (!req.body.empty()) {
            // Parse JSON array [x, y, z...]
            size_t open_b = req.body.find('[');
            size_t close_b = req.body.find(']');
            if (open_b != std::string::npos && close_b != std::string::npos && close_b > open_b) {
                std::string inner = req.body.substr(open_b + 1, close_b - open_b - 1);
                std::istringstream iss(inner);
                std::string token;
                while (std::getline(iss, token, ',')) {
                    try {
                        input_floats.push_back(std::stof(token));
                    } catch (...) {}
                }
            }
        }

        std::vector<float> output_floats;
        if (handler_) {
            output_floats = handler_(input_floats);
        } else {
            output_floats = input_floats; // Default echo identity
        }

        res.status_code = 200;
        res.tensor_payload = output_floats;

        if (req.content_type.find("octet-stream") != std::string::npos) {
            res.content_type = "application/octet-stream";
            res.body.assign(reinterpret_cast<const char*>(output_floats.data()),
                            output_floats.size() * sizeof(float));
        } else {
            res.content_type = "application/json";
            std::ostringstream json_out;
            json_out << "{\"output\":[";
            for (size_t i = 0; i < output_floats.size(); ++i) {
                json_out << output_floats[i] << (i + 1 < output_floats.size() ? "," : "");
            }
            json_out << "],\"outputs\":[";
            for (size_t i = 0; i < output_floats.size(); ++i) {
                json_out << output_floats[i] << (i + 1 < output_floats.size() ? "," : "");
            }
            json_out << "],\"batch_size\":" << output_floats.size() << "}";
            res.body = json_out.str();
        }
    } else {
        res.status_code = 404;
        res.content_type = "application/json";
        res.body = "{\"error\":\"endpoint not found\"}";
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

    {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        stats_.total_requests_served++;
        stats_.total_bytes_received += req.body.size() + req.tensor_payload.size() * sizeof(float);
        stats_.total_bytes_sent += res.body.size();

        // Exponential moving average for latency
        if (stats_.avg_latency_us <= 0.0) {
            stats_.avg_latency_us = latency_us;
        } else {
            stats_.avg_latency_us = 0.9 * stats_.avg_latency_us + 0.1 * latency_us;
        }

        auto elapsed_sec = std::chrono::duration<double>(t1 - start_time_).count();
        if (elapsed_sec > 0.0) {
            stats_.requests_per_sec = static_cast<double>(stats_.total_requests_served) / elapsed_sec;
        }
    }

    return res;
}

void MicroServer::handle_client(int client_fd) {
    // Ensure client socket operates in blocking mode with a timeout
    int flags = ::fcntl(client_fd, F_GETFL, 0);
    ::fcntl(client_fd, F_SETFL, flags & ~O_NONBLOCK);

    struct timeval tv;
    tv.tv_sec = 2;
    tv.tv_usec = 0;
    ::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    std::string raw;
    std::vector<char> buf(65536);
    ssize_t n = ::recv(client_fd, buf.data(), buf.size(), 0);
    if (n <= 0) {
        ::close(client_fd);
        return;
    }
    raw.append(buf.data(), static_cast<size_t>(n));

    // Ensure entire HTTP header block is received
    size_t header_end = raw.find("\r\n\r\n");
    while (header_end == std::string::npos) {
        n = ::recv(client_fd, buf.data(), buf.size(), 0);
        if (n <= 0) break;
        raw.append(buf.data(), static_cast<size_t>(n));
        header_end = raw.find("\r\n\r\n");
    }

    if (header_end == std::string::npos) {
        ::close(client_fd);
        return;
    }

    HttpRequest req;

    // Fast HTTP request line parsing
    size_t line_end = raw.find("\r\n");
    if (line_end != std::string::npos) {
        std::string request_line = raw.substr(0, line_end);
        std::istringstream iss(request_line);
        iss >> req.method >> req.path;
    }

    std::string headers = raw.substr(0, header_end);
    req.body = raw.substr(header_end + 4);

    // Extract Content-Length and ensure complete body is read
    size_t content_length = 0;
    size_t cl_pos = headers.find("Content-Length:");
    if (cl_pos == std::string::npos) cl_pos = headers.find("content-length:");
    if (cl_pos != std::string::npos) {
        size_t cl_end = headers.find("\r\n", cl_pos);
        std::string cl_str = headers.substr(cl_pos + 15, cl_end - cl_pos - 15);
        try {
            content_length = std::stoull(cl_str);
        } catch (...) {}
    }

    while (req.body.size() < content_length) {
        size_t to_read = std::min(buf.size(), content_length - req.body.size());
        n = ::recv(client_fd, buf.data(), to_read, 0);
        if (n <= 0) break;
        req.body.append(buf.data(), static_cast<size_t>(n));
    }

    size_t ct_pos = headers.find("Content-Type:");
    if (ct_pos == std::string::npos) ct_pos = headers.find("content-type:");
    if (ct_pos != std::string::npos) {
        size_t ct_end = headers.find("\r\n", ct_pos);
        req.content_type = headers.substr(ct_pos + 13, ct_end - ct_pos - 13);
    }

    if (req.content_type.find("octet-stream") != std::string::npos && !req.body.empty()) {
        size_t num_f = req.body.size() / sizeof(float);
        req.tensor_payload.resize(num_f);
        std::memcpy(req.tensor_payload.data(), req.body.data(), num_f * sizeof(float));
    }

    HttpResponse res = process_request(req);

    // Formulate response
    std::ostringstream resp_ss;
    resp_ss << "HTTP/1.1 " << res.status_code << " OK\r\n"
            << "Content-Type: " << res.content_type << "\r\n"
            << "Content-Length: " << res.body.size() << "\r\n"
            << "Connection: close\r\n\r\n"
            << res.body;

    std::string resp_str = resp_ss.str();
    ::send(client_fd, resp_str.data(), resp_str.size(), 0);
    ::shutdown(client_fd, SHUT_WR);
    ::close(client_fd);
}

void MicroServer::event_loop() {
#if defined(__APPLE__)
    struct kevent events[64];
    struct timespec timeout;
    timeout.tv_sec = 0;
    timeout.tv_nsec = 10000000; // 10 ms timeout

    while (is_running_.load()) {
        int nev = ::kevent(kq_, nullptr, 0, events, 64, &timeout);
        if (nev < 0) {
            if (errno == EINTR) continue;
            break;
        }

        for (int i = 0; i < nev; ++i) {
            if (static_cast<int>(events[i].ident) == server_fd_) {
                // Incoming new client connection
                struct sockaddr_in client_addr;
                socklen_t client_len = sizeof(client_addr);
                int client_fd = ::accept(server_fd_, reinterpret_cast<struct sockaddr*>(&client_addr), &client_len);
                if (client_fd >= 0) {
                    handle_client(client_fd);
                }
            }
        }
    }
#else
    struct pollfd pfd;
    pfd.fd = server_fd_;
    pfd.events = POLLIN;

    while (is_running_.load()) {
        int ret = ::poll(&pfd, 1, 10);
        if (ret > 0 && (pfd.revents & POLLIN)) {
            struct sockaddr_in client_addr;
            socklen_t client_len = sizeof(client_addr);
            int client_fd = ::accept(server_fd_, reinterpret_cast<struct sockaddr*>(&client_addr), &client_len);
            if (client_fd >= 0) {
                handle_client(client_fd);
            }
        }
    }
#endif
}

ServerStats MicroServer::get_stats() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    return stats_;
}

void MicroServer::reset_stats() {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    stats_ = ServerStats{};
    start_time_ = std::chrono::high_resolution_clock::now();
}

} // namespace serve
} // namespace openkl
