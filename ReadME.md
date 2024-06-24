# Satori Data Science Assignment


### How to run the application

In the root of the repo there is a Dockerfile_cuda, where we have an isolated enviroment that once built it contains all the dependencies to run the project.

in order to build it we need to have docker installed with nvidia libraries in

`docker build -f Dockerfile_cuda -t cuda_assignment .`

(or you could simply get it from docker pull dimitrisl88/cuda_assignment:latest)

and to open the jupyter notebook in order to run it

`docker run --gpus all -p 8888:8888 -v .:/workspace cuda_assignment`

After that you can copy and paste on the browser the url that is produced.

### Repo structure
    
    Assignment.ipynb
    Dockerfile_cuda
    ReadMe.md
    DS_Assignment/ <-- this is the folder that contains the raw data. It is not uploaded for privacy reasons
    helper_functions/ <-- this is the folder that contains several functions help during the training and evaluation of the models.
                    
#### How to evaluate

Open/Rerun the Assignment notebook.
If reruned this notebook operation might take a while.
