#pragma once

#include "openkl/core/types.hpp"
#include "openkl/compute/ndarray.hpp"
#include <string>
#include <vector>
#include <functional>
#include <memory>
#include <atomic>
#include <thread>
#include <mutex>
#include <chrono>

namespace openkl {
namespace serve {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    int max_connections = 1024;
    int worker_threads = 4;
    int batch_timeout_us = 50;
    int max_batch_size = 64;
};

struct ServerStats {
    uint64_t total_requests_served = 0;
    uint64_t total_batches_processed = 0;
    uint64_t total_bytes_received = 0;
    uint64_t total_bytes_sent = 0;
    double avg_latency_us = 0.0;
    double requests_per_sec = 0.0;
    int active_connections = 0;
};

struct HttpRequest {
    std::string method;
    std::string path;
    std::string content_type;
    std::string body;
    std::vector<float> tensor_payload;
};

struct HttpResponse {
    int status_code = 200;
    std::string content_type = "application/json";
    std::string body;
    std::vector<float> tensor_payload;
};

using PredictHandler = std::function<std::vector<float>(const std::vector<float>&)>;
using BatchPredictHandler = std::function<std::vector<std::vector<float>>(const std::vector<std::vector<float>>&)>;

class MicroServer {
public:
    explicit MicroServer(const ServerConfig& config = {});
    ~MicroServer();

    // Disable copy
    MicroServer(const MicroServer&) = delete;
    MicroServer& operator=(const MicroServer&) = delete;

    // Handler registration
    void set_handler(PredictHandler handler);
    void set_batch_handler(BatchPredictHandler handler);

    // Lifecycle
    bool start();
    void stop();
    bool is_running() const { return is_running_.load(); }

    int port() const { return config_.port; }
    const std::string& host() const { return config_.host; }

    // Statistics
    ServerStats get_stats() const;
    void reset_stats();

    // Direct HTTP request processing (in-process micro-benchmark without socket transport)
    HttpResponse process_request(const HttpRequest& req);

private:
    void event_loop();
    void handle_client(int client_fd);

    ServerConfig config_;
    PredictHandler handler_;
    BatchPredictHandler batch_handler_;

    int server_fd_ = -1;
    int kq_ = -1;
    std::atomic<bool> is_running_{false};
    std::unique_ptr<std::thread> server_thread_;

    mutable std::mutex stats_mutex_;
    ServerStats stats_;
    std::chrono::high_resolution_clock::time_point start_time_;
};

} // namespace serve
} // namespace openkl
