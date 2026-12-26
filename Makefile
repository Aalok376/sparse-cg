CXXFLAGS = -O3 -march=native -fopenmp -std=c++17 -Wall
cg: cg.cpp
	$(CXX) $(CXXFLAGS) $< -o $@
bench: cg
	python3 bench.py
