#include "openkl/core/c_data.hpp"
#include "openkl/core/nulls.hpp"
#include <iostream>
#include <stdexcept>

using namespace openkl;
static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

static void empty_stream() {
    Table source({Column::create(DataType::Int64, 0, DeviceType::CPU, "id"),
                  Column::from_strings({}, DeviceType::CPU, "label")});
    c_data::ArrowArrayStream stream{};
    c_data::export_table_to_c_stream(source, &stream);
    auto result = c_data::import_table_from_c_stream(&stream);
    require(result->num_rows() == 0 && result->num_columns() == 2, "empty stream lost schema");
    require(result->get_column("id")->type() == DataType::Int64, "empty stream changed dtype");
    require(result->get_column("label")->type() == DataType::String, "empty string schema lost");
    require(!stream.release, "producer stream was not released");
}

static void sliced_values_and_validity() {
    auto source = Column::from_vector<int64_t>({100, 200, 300, 400}, DeviceType::CPU, "value");
    const uint8_t bits = 0b1101;
    source->set_null_bitmap(Buffer::from_data(&bits, 1, DeviceType::CPU));
    c_data::ArrowSchema schema{};
    c_data::ArrowArray array{};
    c_data::export_column_to_c(*source, &schema, &array);
    array.offset = 1;
    array.length = 2;
    auto result = c_data::import_column_from_c(&schema, &array);
    require(result->size() == 2, "slice length changed");
    require(nulls::is_null(*result, 0) && !nulls::is_null(*result, 1), "slice validity offset ignored");
    require(result->data<int64_t>()[1] == 300, "slice data offset ignored");
    require(!schema.release && !array.release, "import did not release producer structures");
    auto first = std::make_shared<Table>(std::vector<std::shared_ptr<Column>>{result});
    auto joined = Table::concat({first, first});
    require(joined->num_rows() == 4 && nulls::null_count(*joined->get_column(0)) == 2,
            "concatenation lost null bitmap");
}

struct ErrorStreamState { bool released = false; };
static int error_schema(c_data::ArrowArrayStream*, c_data::ArrowSchema* output) {
    Table source({Column::create(DataType::Int64, 0, DeviceType::CPU, "id")});
    c_data::ArrowArray unused{};
    c_data::export_table_to_c_array(source, output, &unused);
    unused.release(&unused);
    return 0;
}
static int error_next(c_data::ArrowArrayStream*, c_data::ArrowArray*) { return 5; }
static const char* error_message(c_data::ArrowArrayStream*) { return "deliberate producer error"; }
static void error_release(c_data::ArrowArrayStream* stream) {
    static_cast<ErrorStreamState*>(stream->private_data)->released = true;
    stream->release = nullptr;
}
static void producer_error() {
    ErrorStreamState state;
    c_data::ArrowArrayStream stream{error_schema, error_next, error_message, error_release, &state};
    bool failed = false;
    try { c_data::import_table_from_c_stream(&stream); }
    catch (const std::runtime_error& error) {
        failed = std::string(error.what()).find("deliberate producer error") != std::string::npos;
    }
    require(failed && state.released, "producer error was swallowed or resources leaked");
}

int main() {
    try {
        empty_stream();
        sliced_values_and_validity();
        producer_error();
        std::cout << "Arrow import correctness checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
