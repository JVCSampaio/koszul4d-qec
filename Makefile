CXX ?= g++
CXXFLAGS ?= -O3 -std=c++20 -fPIC -pthread -Iinclude

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    TARGET := python/koszul4d_qec/libkoszul4d_qec.dylib
    LDFLAGS := -dynamiclib -pthread
else
    TARGET := python/koszul4d_qec/libkoszul4d_qec.so
    LDFLAGS := -shared -pthread
endif

.PHONY: all clean test

all: $(TARGET)

$(TARGET): src/koszul4d_c_api.cpp include/koszul4d_qec.hpp
	$(CXX) $(CXXFLAGS) $(LDFLAGS) src/koszul4d_c_api.cpp -o $(TARGET)

clean:
	rm -f python/koszul4d_qec/libkoszul4d_qec.so python/koszul4d_qec/libkoszul4d_qec.dylib python/koszul4d_qec/koszul4d_qec.dll

test: $(TARGET)
	PYTHONPATH=python python3 -m unittest discover -s tests -v
