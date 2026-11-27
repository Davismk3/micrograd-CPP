#include "engine.hpp"

void trainLinearFunction(float x_input, float y_target, float m_init, float b_init, float step_size = 0.1f) {
    Node x = Node(x_input);
    Node f = Node(y_target); 
    Node m = Node(m_init);
    Node b = Node(b_init);

    Node mx; 
    Node y;
    Node l1;
    Node l2;
    Node L;

    for (int i = 1; i <= 100; ++i) {
        
        // Forward Pass
        mx = m * x; y = mx + b;

        // Loss
        l1 = y - f;  // enforce y to be 5
        
        L = l1 * l1;

        // Backward Pass
        m.gradient = 0.0f;  // so gradients don't accumulate from previous step. now i see why PyTorch requires this.
        b.gradient = 0.0f;
        L.backwardGlobal();

        // Step
        m.value -= m.gradient * step_size;
        b.value -= b.gradient * step_size;

        // Result
        std::cout << "Epoch: " + std::to_string(i) + "\n";
        std::cout << "y(x) = : " + std::to_string(m.value) + " * x + " + std::to_string(b.value) + " = " + std::to_string(y.value) + "\n";
        std::cout << "Loss: " + std::to_string(L.value) + "\n";
    }
}

int main() {
    trainLinearFunction(
        5.0f, // x input
        5.0f, // y target
        1.0f, // m initial guess
        1.0f, // b initial guess
        0.01f // step size (if too large, the loss can explode, not just oscillate)
    );
    return 0;
}

