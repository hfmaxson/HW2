# -*- coding: utf-8 -*-

import numpy as np
import math
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
import pandas as pd

#Kmeans algorithm:

    #1) Define K and initialize random positions for the proposed centroids

    #While position(t) ≠ position(t-1) for all centroids :

        #2) Find the closest point to those centroids

        #3) Calculate the real centroid of the data per cluster and move the propose centroid to that location ​



def Kmeans(Data,K): # Kmeans(Data,int(#Centroids))
    plt.close('all')
    Centroids=5.5*np.random.randn(K,2) # 1) Initial random position for the K centroids
    np.random.seed(2)
    color=list(np.random.choice(range(256), size=(K,3))/256) #random colors for the clusters
    y_pred=np.empty(len(Data)) #Empty vector to store the predicted class for each datapoint
    plt.figure(figsize = (10, 7)) #Figure
    plt.scatter(Data[:,0],Data[:,1], color = 'green', linewidth=4) #Scatter plot of the unsigned datapoints
    plt.scatter(Centroids[:,0],Centroids[:,1], color="magenta",linewidth=4) #Plot the initial value of the centroids
    for h in range(10): #Itrerate 10  times
        cont=0;
        for i in Data: #For to iterate each Datapoint
            Dist=np.zeros(K) #Create a distance vector
            for j in range(K): # For to iterate each centroid
                Dist[j]=math.dist (i,Centroids[j]) # 2.1)Calculates the distance from the datapoint to each centroid
            y_pred[cont]=np.argmin(Dist) #2.2) Get the the closest one
            cont+=1


            for j in range(K): # 3) Recalculate the position of each centroid based on the datapoints assigned as part of the cluster
                CenData=Data[y_pred==j]
                Centroids[j]=[np.mean(CenData[:,0]),np.mean(CenData[:,1])]

        plt.figure(figsize = (10, 7))
        for k in range(K): #Plot the movement of the centroids each iteration
            plt.scatter(Data[y_pred==k,0],Data[y_pred==k,1], color=color[k], linewidth=4)
        plt.scatter(Centroids[:,0],Centroids[:,1], color="magenta",linewidth=4)
        plt.title('Kmeans Iteration= '+str(h))


plt.figure(figsize=(12, 12))
n_samples = 1500
random_state = 170
X, _ = make_blobs(n_samples=n_samples, random_state=random_state,centers=5,cluster_std=5)
plt.scatter(X[:, 0], X[:, 1])
Kmeans(X,6) #Kmeans (Data,K)
