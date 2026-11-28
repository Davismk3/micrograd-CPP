#include "engine.hpp"
#include "nn.hpp"

void trainXOR(MultiLayerPerceptron& r_mlp, std::vector<std::shared_ptr<Node>>& r_ps_x_inputs, std::vector<std::shared_ptr<Node>>& r_ps_y_targets, float step_size) {
    for (int i = 1; i <= 100; ++i) {
        
        // Forward Pass
        std::vector<std::shared_ptr<Node>> ps_y_output = r_mlp.forwardPass(r_ps_x_inputs);

        // Loss
        std::shared_ptr<Node> ps_L = std::make_shared<Node>(0.0f);
        for (int i = 0; i < r_ps_y_targets.size(); ++i) {
            std::shared_ptr<Node> ps_l = *ps_y_output[i] - r_ps_y_targets[i];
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
                r_mlp.layers[i].neurons[j].ps_bias->value = r_mlp.layers[i].neurons[j].ps_bias->gradient * step_size;
            }
        }

        // Result
        std::cout << " \n";
        std::cout << "Epoch: " + std::to_string(i) + "\n";
        std::cout << "Loss: " + std::to_string(ps_L->value) + "\n";
        std::cout << "- \n";
        std::cout << "11 -> " + std::to_string(ps_y_output[0]->value) + ", want 0 \n";
        std::cout << "01 -> " + std::to_string(ps_y_output[1]->value) + ", want 1 \n";
        std::cout << "10 -> " + std::to_string(ps_y_output[2]->value) + ", want 1 \n";
        std::cout << "00 -> " + std::to_string(ps_y_output[3]->value) + ", want 0 \n";
    }
}

int main() {

    // Inputs
    std::vector<std::shared_ptr<Node>> ps_x_inputs = {
        std::make_shared<Node>(1.0f), std::make_shared<Node>(1.0f),  // from 11, want 0
        std::make_shared<Node>(0.0f), std::make_shared<Node>(1.0f),  // from 01, want 1
        std::make_shared<Node>(1.0f), std::make_shared<Node>(0.0f),  // from 10, want 1
        std::make_shared<Node>(0.0f), std::make_shared<Node>(0.0f),  // from 00, want 0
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
        int(ps_x_inputs.size()),    // input layer size
        4,                          // hidden layer 1 size
        4,                          // hidden layer 2 size
        int(ps_y_targets.size())    // output layer size
    });

    // Train
    float step_size = 0.1f;
    trainXOR(mlp, ps_x_inputs, ps_y_targets, step_size);

    return 0;
}

