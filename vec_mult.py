

def vector_vector_multiplication(u,v):
    assert u.shape[0] == v.shape[0]
    #checking if the length of both lists are same 
    #0 is the number of rows.
    #1 is the number of columns
    #u.shape[1] means num of columns
    res= 0.0
    #dot product of 1d matrices give a number not a matrix

    n= u.shape[0]
    print("the matrices for vector vector multiplication are:", u ," and ", v) 

    for i in range(n):
        res+= u[i]*v[i]
        print((i+1),". total so far is, ",res)
         

    return res

def matrix_vector_multiplication(u,v):
    assert u.shape[1] == v.shape[0]
    #number of columns in matrix1 should be same as rows in matrix2

    num_rows=u.shape[0]
    #resulting matrix should have same rows as matrix1

    res= np.zeros(num_rows)
    #initialize 0 matrix to store the results

    for i in range(num_rows):
        res[i]=vector_vector_multiplication(u[i],v)

    print("the matrices for matrix vector multiplication  are:", u ," and ", v)    

    return res 


def matrix_matrix_multiplication(u,v):
    assert u.shape[1]==v.shape[0]
    #checking the columns of first matrix and rows of second matrix

    num_rows=u.shape[0] 
    num_col=v.shape[1] 
    #resultant matrix has rows of first matrix and columns of second matrix  

    res=np.zeros((num_rows,num_col))

    for i in range(num_col):
        vi = v[:,i]
        uvi= matrix_vector_multiplication(u,vi)
        #the answer that we get by multiplying the matrix u by the ith column of v
        res[:, i]=uvi
        #filling up the matrix columnwise

    return res    




import numpy as np
u = np.array([1,2,3])
v = np.array([1,0.5,2,1])
#the shape of this matrix is (4,)
u_matrix=np.array([[2, 4, 5, 6],
              [1, 2, 1, 2],
              [3, 1, 2, 1]])
#shape of this matrix is (3,4)

v_matrix=np.array([[1,   0],
              [0.5, 1],
              [2,   0],
              [1,   1]])      #shape (4,2)
print("result is:\n",matrix_matrix_multiplication(u_matrix,v_matrix))



