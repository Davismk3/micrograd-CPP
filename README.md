# micrograd-CPP
Brushing up on NN fundamentals for an interview. Decided to rewrite Andrej Karpathy's micrograd (Python) in C++. Many classes and methods are renamed for my own understanding. It's easier for me to understand Karpathy's `Value` object renamed to `Node`, for example.

I learned how (and why) to use shared pointers and pointers to functions for this. It's no wonder why Python is the preferred language...

### Learn m and b for y = mx + b

`nn_linear.cpp` is my first model built from scratch without Torch and without a tutorial. This is a great example of an NN learning a solution that a human (myself) didn't consider; it's a very simple example, but I can imagine scaling it up to larger models and harder problems. The script trains a model to learn `m` and `b` for `y=mx+b`, where the target is `y=5` and the input is `x=5`. I expected the model to return `m=0` and `b=5`---the obvious answer. However, it converged to `m=0.807692` and `b=0.961538`, which for a brief moment I thought was incorrect, and perhaps I made a mistake in the model, but it is perfectly valid.  

### Learn XOR gate

`nn_xor.cpp` learns the XOR gate. I made this model in Torch when I was first learning that library. 

# How To Run

Download the files. From the parent directory, run either `g++ nn_linear.cpp -o nn_linear &&  ./nn_linear` for `nn_linear.cpp`, or `// g++ nn_xor.cpp -o nn_xor &&  ./nn_xor` for `nn_xor.cpp`.
