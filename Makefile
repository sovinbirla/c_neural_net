# Makefile for the C++ XOR neural network
CXX      := g++
CXXFLAGS := -std=c++11 -O2 -Wall -Wextra
TARGET   := xor_nn
SRCS     := src/main.cpp src/nn.cpp src/utils.cpp
OBJS     := $(SRCS:.cpp=.o)

all: $(TARGET)

run: $(TARGET)
	./$(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) $(TARGET)

.PHONY: all clean run