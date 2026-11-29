#include "openkl/pack/packager.hpp"
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "OpenKL Packager (openkl-pack) v1.0\n"
                  << "Compiles OpenKL computational graphs into self-contained stripped binaries (< 2MB).\n"
                  << "Usage: openkl-pack --out <output_executable> [--test-mlp]\n";
        return 0;
    }

    std::string out_path = "model_app";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        }
    }

    // Default test MLP if specified
    openkl::pack::ModelSpec spec;
    spec.model_name = "test_mlp";
    spec.input_dim = 4;
    spec.output_dim = 2;

    openkl::pack::LayerSpec l1;
    l1.name = "linear1";
    l1.in_features = 4;
    l1.out_features = 8;
    l1.activation = openkl::pack::ActivationType::ReLU;
    l1.has_bias = true;
    l1.weights.resize(4 * 8, 0.5f);
    l1.bias.resize(8, 0.1f);
    spec.layers.push_back(l1);

    openkl::pack::LayerSpec l2;
    l2.name = "linear2";
    l2.in_features = 8;
    l2.out_features = 2;
    l2.activation = openkl::pack::ActivationType::None;
    l2.has_bias = false;
    l2.weights.resize(8 * 2, 0.25f);
    spec.layers.push_back(l2);

    std::cout << "[*] Packaging OpenKL model to standalone binary: " << out_path << std::endl;
    bool ok = openkl::pack::Packager::export_standalone(spec, out_path);
    if (!ok) {
        std::cerr << "[-] Error: Failed to compile standalone binary." << std::endl;
        return 1;
    }

    size_t sz = openkl::pack::Packager::get_binary_size_bytes(out_path);
    std::cout << "[+] Successfully generated standalone binary!\n"
              << "    - File path: " << out_path << "\n"
              << "    - Binary size: " << sz << " bytes ("
              << (static_cast<double>(sz) / (1024.0 * 1024.0)) << " MB)\n";
    return 0;
}
