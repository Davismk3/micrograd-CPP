#include "engine.hpp"
#include "nn.hpp"

#include <utility>

void trainXOR(MultiLayerPerceptron& r_mlp, std::vector<std::vector<std::shared_ptr<Node>>>& r_ps_x_inputs, std::vector<std::shared_ptr<Node>>& r_ps_y_targets, float step_size) {
    
    // Training Step
    for (int i = 1; i <= 1000; ++i) {

        // Each x Input
        for (int x = 0; x < r_ps_x_inputs.size(); ++x) {
        
            // Forward Pass
            std::vector<std::shared_ptr<Node>> ps_y_output = r_mlp.forwardPass(r_ps_x_inputs[x]);

            // Loss
            std::shared_ptr<Node> ps_L = std::make_shared<Node>(0.0f);
            for (int i = 0; i < r_ps_y_targets.size(); ++i) {
                std::shared_ptr<Node> ps_l = *ps_y_output[0] - r_ps_y_targets[x];
                std::shared_ptr<Node> ps_ll = *ps_l * ps_l;
                ps_L = *ps_L + ps_ll;
            }

            // Zero Gradients
            for (int i = 0; i < r_mlp.layers.size(); ++i) {
                for (int j = 0; j < r_mlp.layers[i].neurons.size(); ++j) {
                    for (int k = 0; k < r_mlp.layers[i].neurons[j].ps_weights.size(); ++k) {
                        r_mlp.layers[i].neurons[j].ps_weights[k]->gradient = 0.0f;
                    }
                    r_mlp.layers[i].neurons[j].ps_bias->gradient = 0.0f;
                }
            }

            // Backward Pass
            ps_L->backwardGlobal();

            // Step
            for (int i = 0; i < r_mlp.layers.size(); ++i) {
                for (int j = 0; j < r_mlp.layers[i].neurons.size(); ++j) {
                    for (int k = 0; k < r_mlp.layers[i].neurons[j].ps_weights.size(); ++k) {
                        r_mlp.layers[i].neurons[j].ps_weights[k]->value -= r_mlp.layers[i].neurons[j].ps_weights[k]->gradient * step_size;
                    }
                    r_mlp.layers[i].neurons[j].ps_bias->value -= r_mlp.layers[i].neurons[j].ps_bias->gradient * step_size;
                }
            }

            // Result
            std::cout << " \n";
            std::cout << "Epoch: " + std::to_string(i) + "\n";
            std::cout << "Loss: " + std::to_string(ps_L->value) + "\n";
            std::cout << "- \n";
            std::cout << std::to_string(r_ps_x_inputs[x][0]->value) + " " + std::to_string(r_ps_x_inputs[x][1]->value) + " -> " + std::to_string(ps_y_output[0]->value) + "\n";
        }
    }
}

int main() {

    // Inputs
    std::vector<std::vector<std::shared_ptr<Node>>> ps_x_inputs = {
        {std::make_shared<Node>(1.0f), std::make_shared<Node>(1.0f)},
        {std::make_shared<Node>(0.0f), std::make_shared<Node>(1.0f)},
        {std::make_shared<Node>(1.0f), std::make_shared<Node>(0.0f)},
        {std::make_shared<Node>(0.0f), std::make_shared<Node>(0.0f)},
    };

    // Targets
    std::vector<std::shared_ptr<Node>> ps_y_targets = {
        std::make_shared<Node>(0.0f),
        std::make_shared<Node>(1.0f),
        std::make_shared<Node>(1.0f),
        std::make_shared<Node>(0.0f),
    };

    // NN
    MultiLayerPerceptron mlp({
        2,  // input layer size
        4,  // hidden layer 1 size
        4,  // hidden layer 2 size
        1   // output layer size
    });

    // Train
    float step_size = 0.1f;
    trainXOR(mlp, ps_x_inputs, ps_y_targets, step_size);

    return 0;
}

//g++ -std=c++17 nn_xor.cpp -o nn_xor && ./nn_xor 