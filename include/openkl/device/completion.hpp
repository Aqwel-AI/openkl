#pragma once
namespace openkl {
// A backend-owned completion point. wait() must submit deferred work, retain
// native resources until completion, and propagate execution failures.
class Completion {
public:
    virtual ~Completion() = default;
    virtual void wait() = 0;
    virtual bool ready() const = 0;
};
}
