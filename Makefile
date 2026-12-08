CXX ?= g++
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

SIMD_FLAGS :=
ifeq ($(UNAME_M),x86_64)
    SIMD_FLAGS := -mavx2 -mfma
endif
ifeq ($(UNAME_M),AMD64)
    SIMD_FLAGS := -mavx2 -mfma
endif

CXXFLAGS ?= -O3 -std=c++20 -fPIC -pthread $(SIMD_FLAGS) -Iinclude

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
