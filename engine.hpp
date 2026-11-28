#include <iostream>
#include <stdexcept>
#include <vector>
#include <list>
#include <set>
#include <functional>
#include <random>
#include <memory>

struct Node : public std::enable_shared_from_this<Node> {
     // shared ptr moves Node instances from stack (temporary storage) to heap (long-term storage) before leaving scope

    Node(float _value = 0.0f, float _gradient = 0.0f, std::vector<std::shared_ptr<Node>> _children = {}, std::function<void(Node&)> _backward = nullptr) {
        value = _value;
        gradient = _gradient;
        ps_children = _children;
        backwardLocal = _backward;
    }

    float value = 0.0f;
    float gradient = 0.0f;
    std::vector<std::shared_ptr<Node>> ps_children = {};  // shared_ptr needed to put object on the heap like Python
    std::function<void(Node&)> backwardLocal = nullptr;  // this is how to define a ptr to a function; need ptr because backwardLocal's definition is dynamic; can't redefine a reference

    std::shared_ptr<Node> operator+(std::shared_ptr<Node>& ps_other_node) {
        std::shared_ptr<Node> ps_this = shared_from_this();  // 'this' must be a shared ptr to match Python reference behavior and avoid out-of-scope deletions; I do appreciate C++'s versatility
        auto ps_out_node = std::make_shared<Node>(
            value + ps_other_node->value, 
            0.0f, 
            std::vector<std::shared_ptr<Node>>{ps_this, ps_other_node}, 
            nullptr
        );
        ps_out_node->backwardLocal = [ps_this, ps_other_node](Node& r_out_node_grad_defined) {
            ps_this->gradient += 1.0f * r_out_node_grad_defined.gradient;  // for y = a + x, y' = 1.0
            ps_other_node->gradient += 1.0f * r_out_node_grad_defined.gradient;  // '+=' used, not '=' to properly define the chain rule for multivariate cases
        };
        return ps_out_node;
    }

    std::shared_ptr<Node> operator*(std::shared_ptr<Node>& ps_other_node) {
        std::shared_ptr<Node> ps_this = shared_from_this();
        auto ps_out_node = std::make_shared<Node>(
            value * ps_other_node->value, 
            0.0f, 
            std::vector<std::shared_ptr<Node>>{ps_this, ps_other_node}, 
            nullptr
        );
        ps_out_node->backwardLocal = [ps_this, ps_other_node](Node& r_out_node_grad_defined) {
            ps_this->gradient += ps_other_node->value * r_out_node_grad_defined.gradient;  // for y = a * x, y' = a
            ps_other_node->gradient += ps_this->value * r_out_node_grad_defined.gradient;
        };
        return ps_out_node;
    }

    std::shared_ptr<Node> pow(float exponent) {
        std::shared_ptr<Node> ps_this = shared_from_this();
        auto ps_out_node = std::make_shared<Node>(
            std::pow(value, exponent), 
            0.0f, 
            std::vector<std::shared_ptr<Node>>{ps_this}, 
            nullptr
        );
        ps_out_node->backwardLocal = [ps_this, exponent](Node& out_node_grad_defined) {
            ps_this->gradient += exponent * std::pow(ps_this->value, exponent - 1.0f) * out_node_grad_defined.gradient;
        };
        return ps_out_node;
    }

    std::shared_ptr<Node> operator-(std::shared_ptr<Node>& ps_other_node) {
        auto ps_negate_node = std::make_shared<Node>(-1.0f);
        std::shared_ptr<Node> ps_negated_other = *ps_other_node * ps_negate_node; 
        return *this + ps_negated_other;
    }

    std::shared_ptr<Node> tanh() {
        float a = std::exp(value);
        float b = std::exp(-value);
        float tanh = (a - b) / (a + b);
        std::shared_ptr<Node> ps_this = shared_from_this();
        auto ps_out_node = std::make_shared<Node>(
            tanh, 
            0.0f, 
            std::vector<std::shared_ptr<Node>>{ps_this}, 
            nullptr
        );
        ps_out_node->backwardLocal = [ps_this, tanh](Node& r_out_node_grad_defined) {
            ps_this->gradient += (1.0f - (tanh * tanh)) * r_out_node_grad_defined.gradient;
        };
        return ps_out_node;
    }

    void buildGraph(std::shared_ptr<Node>& ps_node, std::vector<std::shared_ptr<Node>>& r_graph, std::set<std::shared_ptr<Node>>& r_visited) {
        if (r_visited.find(ps_node) == r_visited.end()) {
            r_visited.insert(ps_node);
            for (auto p_child : ps_node->ps_children) {
                buildGraph(p_child, r_graph, r_visited);
            }
            r_graph.push_back(ps_node);
        }
    };

    void backwardGlobal() {
        std::shared_ptr<Node> ps_this = shared_from_this();
        std::vector<std::shared_ptr<Node>> p_graph = {};
        std::set<std::shared_ptr<Node>> p_visited = {};

        buildGraph(ps_this, p_graph, p_visited);

        gradient = 1.0f;
        for (auto pp_node = p_graph.rbegin(); pp_node != p_graph.rend(); ++pp_node) {
            if ((*pp_node)->backwardLocal) (*pp_node)->backwardLocal(**pp_node);
        }
    }
};