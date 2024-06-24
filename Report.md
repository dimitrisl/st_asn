# Satori Assignment report

In this document i will document some of the parts that might not

be fully straighforward from the jupyter-notebook. Such as the reasoning

behind the choice for every model, the pros and cons of each one as well as a final conlcusion.

### Outline

Opening the notebook we can see the procedure of 

- Loading the data.
- Perform EDA on them.
- Set up simple baseline model.
- Use incrementaly more complex models and see their performance on a validation set.
- Evaluate the learning ability of the models by incrementally giving them more data.
- Perform tuning.
- Lock on the best performance of the model (on a specific validation set).
- Perform the final evaluation on the test dataset.

For the first steps i used a dummy classifier a logistic regression and xgboost. These models can supply a good intuition if further complexity is needed in the modelling.

It seems that logistic regression performed better in almost all of the cases for every kind of preprocessing. This could be for a various set of reasons. One of them is the sparcity of the data, xgboost really struggles with high-dimentional data.
With more tuning it could prove better, but that was out of the scope of the assignment.  A dimentionality reduction (SVD or PCA) technique could actually help it's performance.

Finally as a last step i decided to fine tune a BERT and see if those underlying features that existed could be "caught" by a much more complex architecture. Overall the transformers architecure achieved a
macro f1 score that is better than the previous models. But in order to fine tune that model i had to use gpu, which will not be always the best option because of the cost.


#### Future Work

If time permitted i could've:

- Perform a much deeper hyperparameter tuning (in both transformers and the other Ml models).
- Tried word vectors as an encoding mechanism instead of tf-idf (for the traditional ML models).
- Perfomed some data augmentation, creating new sentences (paraphrased using google translate to french and then back to english, or by using an LLM).
- Allowed longer training on transformers.