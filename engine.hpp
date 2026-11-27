#include <iostream>
#include <vector>
#include <list>
#include <set>
#include <functional>
#include <random>

struct Node {

    Node(float _value = 0.0f, float _gradient = 0.0f, std::vector<Node*> _children = {}, std::function<void(Node&)> _backward = nullptr) {
        value = _value;
        gradient = _gradient;
        p_children = _children;
        backwardLocal = _backward;
    }

    float value = 0.0f;
    float gradient = 0.0f;
    std::vector<Node*> p_children = {};
    std::function<void(Node&)> backwardLocal = nullptr;

    Node operator+(Node& other_node) {
        Node out_node = Node(value + other_node.value, 0.0f, {this, &other_node}, nullptr);

        out_node.backwardLocal = [this, &other_node](Node& r_out_node_grad_defined) {
            gradient += 1.0f * r_out_node_grad_defined.gradient;
            other_node.gradient += 1.0f * r_out_node_grad_defined.gradient;
        };

        return out_node;
    }

    Node operator*(Node& other_node) {
        Node out_node = Node(value * other_node.value, 0.0f, {this, &other_node}, nullptr);

        out_node.backwardLocal = [this, &other_node](Node& r_out_node_grad_defined) {
            gradient += other_node.value * r_out_node_grad_defined.gradient;
            other_node.gradient += value * r_out_node_grad_defined.gradient;
        };

        return out_node;
    }

    Node pow(float exponent) {
        Node out_node = Node(std::pow(value, exponent), 0.0f, {this}, nullptr);

        out_node.backwardLocal = [this, exponent](Node& out_node_grad_defined) {
            gradient += exponent * std::pow(value, exponent - 1.0f) * out_node_grad_defined.gradient;
        };

        return out_node;
    }

    Node operator-(Node& other_node) {
        Node* negate_node = new Node(-1.0f);
        Node* prod_node = new Node(other_node * (*negate_node));
        // 'new' needed to move negate node from stack (temporary storage) to heap (long-term storage) before leaving scope
        return (*prod_node) + (*this);
    }

    Node tanh() {
        float a = std::exp(value);
        float b = std::exp(-value);
        float tanh = (a - b) / (a + b);

        Node out_node = Node(tanh, 0.0f, {this}, nullptr);

        out_node.backwardLocal = [this, tanh](Node& r_out_node_grad_defined) {
            gradient += (1.0f - (tanh * tanh)) * r_out_node_grad_defined.gradient;
        };

        return out_node;
    }

    void buildGraph(Node* p_node, std::vector<Node*>& r_graph, std::set<Node*>& r_visited) {
        if (r_visited.find(p_node) == r_visited.end()) {
            r_visited.insert(p_node);
            for (Node* p_child : p_node->p_children) {
                buildGraph(p_child, r_graph, r_visited);
            }
            r_graph.push_back(p_node);
        }
    };

    void backwardGlobal() {
        std::vector<Node*> p_graph = {};
        std::set<Node*> p_visited = {};

        buildGraph(this, p_graph, p_visited);

        gradient = 1.0f;
        for (auto pp_node = p_graph.rbegin(); pp_node != p_graph.rend(); ++pp_node) {
            if ((*pp_node)->backwardLocal) (*pp_node)->backwardLocal(**pp_node);
        }
    }
};
