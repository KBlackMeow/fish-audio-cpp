// src/utils/errors.h
#pragma once
#include <stdexcept>
#include <string>

namespace fish {

// The caller's input is invalid; HTTP handlers report it as 4xx.
class InvalidRequest : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

}  // namespace fish
