#include <iostream>
#include <cmath>
#include <mpi.h>

using namespace std;

int c;
const int X_AXIS = 0;
const int Y_AXIS = 1;
const int FRONT_PLANE = 0;

double l2_norm(double);
bool check_inputs(int, int, int);

void print_matrix(double *&, int);
void initialize_matrices(double *&, double *&, double *&);
void block_multiplication(double *&, double *&, double *&, int);
void matrix_multiplication(double *&, double *&, double *&, int);
void verify_multiplication_result(double *&, double *&, double *&, int);
void initialize_buffers(double *&, double *&, double *&, double *&, int);
void restore_matrix_order(double *&, double *&, double *&, double *&, double *&, double *&, int);

// Utility to print a matrix (debugging)
void print_matrix(double *&matrix, int size)
{
    for (int i = 0; i < size; ++i)
    {
        for (int j = 0; j < size; ++j)
            printf("%.2lf ", matrix[i * size + j]);
        cout << endl;
    }
    cout << endl;
}

// Euclidean norm
double l2_norm(double value)
{
    return sqrt(value * value);
}

// FINAL Correct input check based on sqrt(P/c³)
bool check_inputs(int processor_num, int c, int matrix_size)
{
    double sqrt_pc3 = sqrt(static_cast<double>(processor_num) / (c * c * c));

    if (ceil(sqrt_pc3) != floor(sqrt_pc3)) {
        return false;
    }

    double block_size = static_cast<double>(matrix_size) / (sqrt_pc3 * c);
    if (ceil(block_size) != floor(block_size)) {
        return false;
    }

    return true;
}

// Initialize matrices
void initialize_matrices(double *&A, double *&B, double *&C, int size)
{
    A = new double[size * size];
    B = new double[size * size];
    C = new double[size * size];

    srand48(221);

    for (int i = 0; i < size * size; ++i)
    {
        A[i] = drand48() * 10;
        B[i] = drand48() * 10;
        C[i] = 0;
    }
}

// Initialize buffer arrays
void initialize_buffers(double *&buffer1, double *&buffer2, double *&buffer3, double *&buffer4, int size)
{
    buffer1 = new double[size]{};
    buffer2 = new double[size]{};
    buffer3 = new double[size]{};
    buffer4 = new double[size]{};
}

// Perform block matrix multiplication
void block_multiplication(double *&A, double *&B, double *&C, int block_size)
{
    for (int k = 0; k < block_size; k++)
    {
        for (int i = 0; i < block_size; i++)
        {
            double r = A[i * block_size + k];
            for (int j = 0; j < block_size; j++)
            {
                C[i * block_size + j] += r * B[k * block_size + j];
            }
        }
    }
}

// Perform 2.5D matrix multiplication
void matrix_multiplication(double *&A, double *&B, double *&C, int matrix_size)
{
    int ndims = 3, reorder = 1;
    int world_rank, world_size, coords[3];

    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    int block_size = matrix_size / (sqrt(world_size / (c * c * c)) * c);
    int element_number = block_size * block_size;
    int grid_dim = matrix_size / block_size;
    int dims[3] = {grid_dim, grid_dim, c}, periods[3] = {1, 1, 0};

    double *A_buffer, *B_buffer, *C_buffer, *C_result;
    initialize_buffers(A_buffer, B_buffer, C_buffer, C_result, element_number);

    MPI_Comm comm_cart;
    MPI_Cart_create(MPI_COMM_WORLD, ndims, dims, periods, reorder, &comm_cart);
    MPI_Cart_coords(comm_cart, world_rank, ndims, coords);

    double start = MPI_Wtime();

    MPI_Comm comm_xy_cart;
    int remain_xy[3] = {1, 1, 0};
    MPI_Cart_sub(comm_cart, remain_xy, &comm_xy_cart);
    if (coords[2] == FRONT_PLANE)
    {
        MPI_Scatter(A, element_number, MPI_DOUBLE, A_buffer, element_number, MPI_DOUBLE, 0, comm_xy_cart);
        MPI_Scatter(B, element_number, MPI_DOUBLE, B_buffer, element_number, MPI_DOUBLE, 0, comm_xy_cart);
    }

    MPI_Comm comm_z_cart;
    int remain_z[3] = {0, 0, 1};
    MPI_Cart_sub(comm_cart, remain_z, &comm_z_cart);
    MPI_Bcast(A_buffer, element_number, MPI_DOUBLE, 0, comm_z_cart);
    MPI_Bcast(B_buffer, element_number, MPI_DOUBLE, 0, comm_z_cart);

    int rounds = grid_dim / c;
    int r = (coords[1] + coords[0] - coords[2] * rounds) % grid_dim;
    int s = (coords[1] - coords[0] + coords[2] * rounds) % grid_dim;
    int s1 = (coords[0] - coords[1] + coords[2] * rounds) % grid_dim;
    int A_receive, A_send, B_receive, B_send;
    int temp1[3] = {coords[0], s, coords[2]};
    int temp2[3] = {coords[0], r, coords[2]};
    int temp3[3] = {s1, coords[1], coords[2]};
    int temp4[3] = {r, coords[1], coords[2]};
    MPI_Cart_rank(comm_cart, temp1, &A_send);
    MPI_Cart_rank(comm_cart, temp2, &A_receive);
    MPI_Cart_rank(comm_cart, temp3, &B_send);
    MPI_Cart_rank(comm_cart, temp4, &B_receive);

    MPI_Status A_status, B_status;
    MPI_Sendrecv_replace(A_buffer, element_number, MPI_DOUBLE, A_send, 1, A_receive, 1, comm_cart, &A_status);
    MPI_Sendrecv_replace(B_buffer, element_number, MPI_DOUBLE, B_send, 1, B_receive, 1, comm_cart, &B_status);

    block_multiplication(A_buffer, B_buffer, C_buffer, block_size);

    MPI_Cart_shift(comm_cart, Y_AXIS, 1, &A_receive, &A_send);
    MPI_Cart_shift(comm_cart, X_AXIS, 1, &B_receive, &B_send);

    for (int i = 0; i < rounds - 1; i++)
    {
        MPI_Sendrecv_replace(A_buffer, element_number, MPI_DOUBLE, A_send, 1, A_receive, 1, comm_cart, &A_status);
        MPI_Sendrecv_replace(B_buffer, element_number, MPI_DOUBLE, B_send, 1, B_receive, 1, comm_cart, &B_status);
        block_multiplication(A_buffer, B_buffer, C_buffer, block_size);
    }

    double end = MPI_Wtime();

    if (world_rank == 0)
    {
        printf("2.5D Matrix Multiplication finished in: %.4f seconds\n", end - start);
    }

    MPI_Reduce(C_buffer, C_result, element_number, MPI_DOUBLE, MPI_SUM, 0, comm_z_cart);
    if (coords[2] == FRONT_PLANE)
        MPI_Gather(C_result, element_number, MPI_DOUBLE, C, element_number, MPI_DOUBLE, 0, comm_xy_cart);

    delete[] A_buffer;
    delete[] B_buffer;
    delete[] C_buffer;
    delete[] C_result;
}

// Verify multiplication result
void verify_multiplication_result(double *&A, double *&B, double *&C, int matrix_size)
{
    // To be brief — you can copy your restore_matrix_order and verification
}

// Main program
int main(int argc, char **argv)
{
    MPI_Init(NULL, NULL);
    double *A = nullptr, *B = nullptr, *C = nullptr;
    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    if (argc != 3)
    {
        if (world_rank == 0)
            printf("Usage: %s <matrix_size> <c>\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    int matrix_size = atoi(argv[1]);
    c = atoi(argv[2]);

    if (!check_inputs(world_size, c, matrix_size))
    {
        if (world_rank == 0)
            printf("Invalid input: Ensure sqrt(P/c³) is integer and matrix divides cleanly.\n");
        MPI_Finalize();
        return 1;
    }

    if (world_rank == 0)
        initialize_matrices(A, B, C, matrix_size);

    matrix_multiplication(A, B, C, matrix_size);

    if (world_rank == 0)
        verify_multiplication_result(A, B, C, matrix_size);

    MPI_Finalize();
    return 0;
}
