#pragma once

#include "engine.hpp"

#include <random>
#include <chrono>
#include <ctime>
#include <cmath>
#include <cstdint>

inline float randomFloat(float upper, float lower) {
    static std::mt19937 gen(std::random_device{}());
    std::uniform_real_distribution<float> distrib(lower, upper);
    return distrib(gen);
}

struct Neuron {

    Neuron(int node_inputs_count) {
        for (int i = 0; i < node_inputs_count; ++i) ps_weights.push_back(std::make_shared<Node>(randomFloat(1.0f, -1.0f)));
        ps_bias = std::make_shared<Node>(randomFloat(1.0f, -1.0f));
    }

    std::vector<std::shared_ptr<Node>> ps_weights = {};
    std::shared_ptr<Node> ps_bias = std::make_shared<Node>(-1.0f);

    std::shared_ptr<Node> forwardPass(std::vector<std::shared_ptr<Node>>& ps_nodes_input) {
        std::shared_ptr<Node> ps_linear_pass;
        std::shared_ptr<Node> ps_tanh_pass;

        for (int i = 0; i < ps_nodes_input.size(); ++i) {
            //std::shared_ptr<Node> ps_intermediate = *ps_weights[i] * ps_nodes_input[i];
            if (ps_linear_pass == nullptr) ps_linear_pass = *ps_weights[i] * ps_nodes_input[i];
            else ps_linear_pass = *(*ps_weights[i] * ps_nodes_input[i]) + ps_linear_pass;
        }
        ps_linear_pass = *ps_linear_pass + ps_bias;
        ps_tanh_pass = ps_linear_pass->tanh();

        return ps_tanh_pass;
    }
};

struct Layer {

    Layer(int nodes_input_count, int nodes_output_count) {
        // std::vector<Node>& r_nodes_input;
        // std::vector<Node>& r_nodes_output;

        for (int i = 0; i < nodes_output_count; ++i) {
            neurons.push_back(Neuron(nodes_input_count));  // each neuron in the layer is attached to all inputs
        }
    }

    std::vector<Neuron> neurons;

    std::vector<std::shared_ptr<Node>> forwardPass(std::vector<std::shared_ptr<Node>>& ps_nodes_input) {
        std::vector<std::shared_ptr<Node>> ps_node_outputs = {};
        for (int i = 0; i < neurons.size(); ++i) ps_node_outputs.push_back(neurons[i].forwardPass(ps_nodes_input));
        return ps_node_outputs;
    }
    
};

struct MultiLayerPerceptron {

    MultiLayerPerceptron(std::vector<int> node_counts) {
        //std::vector<Node> nodes_input = {};
        //std::vector<std::vector<Node>> nodes_outputs = {};
        for (int i = 0; i + 1 < node_counts.size(); ++i) layers.push_back(Layer(node_counts[i], node_counts[i+1]));
    }
    
    std::vector<Layer> layers = {};

    std::vector<std::shared_ptr<Node>> forwardPass(std::vector<std::shared_ptr<Node>>& ps_nodes_input) {
        std::vector<std::shared_ptr<Node>> x = ps_nodes_input;
        for (int i = 0; i < layers.size(); ++i) x = layers[i].forwardPass(x);
        return x;
    }
};

/*int main() {
    std::vector<std::shared_ptr<Node>> ps_node_inputs = {std::make_shared<Node>(0.25f), std::make_shared<Node>(0.75f)};

    int x_size = int(ps_node_inputs.size());
    int y_size = 1;

    MultiLayerPerceptron mlp({x_size, 4, 4, y_size});

    std::cout << std::to_string(mlp.forwardPass(ps_node_inputs)[0]->value) + "\n";
    return 0;
}*/

