CXX      ?= clang++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
OMP_CXX  ?= g++
OMPFLAGS ?= -O3 -ffast-math -std=c++17 -fopenmp -march=native -Wall -Wextra

BUILD_DIR := build

.PHONY: all survivallang_v3 clean

all: $(BUILD_DIR)/dendritic $(BUILD_DIR)/pccortex $(BUILD_DIR)/survival_lang

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/dendritic: src/dendritic/dendritic_cli.cpp src/dendritic/dendritic_core.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/dendritic/dendritic_cli.cpp -o $@

$(BUILD_DIR)/pccortex: src/pccortex/pccortex_cli.cpp src/pccortex/pccortex_core.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/pccortex/pccortex_cli.cpp -o $@

$(BUILD_DIR)/survival_lang: src/survivallang/survival_lang.cpp src/pccortex/pccortex_core.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/survivallang/survival_lang.cpp -o $@

# Requires GCC / OpenMP (e.g. Linux or Kaggle CPU)
survivallang_v3: src/survivallang/survivallang_v3.cpp src/pccortex/pccortex_core.hpp | $(BUILD_DIR)
	$(OMP_CXX) $(OMPFLAGS) src/survivallang/survivallang_v3.cpp -o $(BUILD_DIR)/survivallang_v3

clean:
	rm -rf $(BUILD_DIR)
