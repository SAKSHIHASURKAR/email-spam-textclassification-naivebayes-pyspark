
# Email Spam Detection Using Naive Bayes in PySpark

A scalable machine learning pipeline built with PySpark that classifies emails as Spam or Ham using Multinomial, Complement, and Bernoulli Naive Bayes algorithms.


## Overview 
Email spam remains one of the most common cybersecurity and communication challenges, leading to wasted time, phishing attacks, and reduced productivity. This project develops a scalable spam detection system using Apache Spark (PySpark) and machine learning techniques to automatically classify emails as Spam or Ham (Legitimate Email).

The project reconstructs email text from a word-frequency dataset, performs natural language processing (NLP), generates TF-IDF features, and trains three Naive Bayes variants:

**Multinomial Naive Bayes**  
**Complement Naive Bayes**  
**Bernoulli Naive Bayes**

The models are evaluated and compared using multiple performance metrics and visualisations to identify the most effective spam detection approach.

## Problem Statement 
Unwanted spam emails create security risks, consume resources, and negatively impact user experience. Traditional manual filtering methods are inefficient and impractical for large-scale email systems.

The objective of this project is to build an accurate and scalable machine learning model capable of automatically distinguishing spam emails from legitimate emails using word-frequency features and probabilistic classification techniques in a distributed PySpark environment.
## Dataset 
| Attribute       | Description           |
| --------------- | --------------------- |
| File Name       | `emails.csv`          |
| Format          | Word-Frequency Matrix |
| Target Variable | Spam/Ham Label        |
| Label Encoding  | `1 = Spam`, `0 = Ham` |

***Dataset Structure***  
The dataset follows a Bag-of-Words representation where:   
•	Each column represents a word.     
•	Each value indicates the frequency of that word in an email.     
•	The final column contains the class label.    

***Preprocessing***   
•	Word-frequency columns are used to reconstruct email text.     
•	Labels are converted into readable categories:    
o	**Spam**   
o	**Ham**

## Tools and Technologies

| Tool / Library         | Purpose                     |
| ---------------------- | --------------------------- |
| Python 3.x             | Core Programming Language   |
| Apache Spark (PySpark) | Distributed Data Processing |
| PySpark MLlib          | Machine Learning Models     |
| RegexTokenizer         | Text Tokenization           |
| StopWordsRemover       | Stop Word Removal           |
| CountVectorizer        | Feature Extraction          |
| IDF                    | TF-IDF Feature Generation   |
| Pandas                 | Data Analysis               |
| NumPy                  | Numerical Computation       |
| Matplotlib             | Data Visualization          |
| Seaborn                | Statistical Visualization   |
| Scikit-Learn           | ROC Curve Generation        |
| Google Colab           | Development Environment     |

## Methods 

1. **Data Loading**   
•	Load the email dataset into a Spark DataFrame.     
•	Infer schema automatically.     
•	Clean column names for consistency. 

2. **Email Reconstruction**   
•	Rebuild email text from word-frequency columns.    
•	Each word is repeated according to its frequency count.    
•	A User Defined Function (UDF) is used for reconstruction. 

3. **Label Encoding**   
•	Convert binary labels into categorical labels:   
	0 → Ham   
	1 → Spam 
   
•	Apply StringIndexer for machine learning compatibility. 

4. **Text Preprocessing**
***Tokenization***   
•	Split reconstructed text into tokens using RegexTokenizer. 
Stop Word Removal   
•	Remove common English stop words. 
Feature Engineering     

**Generate numerical features using:**   
•	CountVectorizer   
•	TF-IDF (Term Frequency–Inverse Document Frequency)

5. **Model Training**  
Three Naive Bayes classifiers are trained and evaluated.   
Multinomial Naive Bayes   
•	Uses term-frequency information.    
•	Suitable for text classification problems.    
Complement Naive Bayes   
•	Improved version of Multinomial NB.     
•	Better suited for imbalanced datasets.     
Bernoulli Naive Bayes  
•	Uses binary word occurrence features.    
•	Considers only presence or absence of words.     

6. **Model Evaluation**  
Models are evaluated using:  
•	Accuracy   
•	Precision   
•	Recall   
•	F1-Score   
•	ROC-AUC  

7. **Error Analysis**  
•	Identify misclassified emails.   
•	Investigate reasons for incorrect predictions.   
•	Suggest future feature engineering improvements.




   
## Key Insights  
•	Word-frequency features can effectively reconstruct email content for NLP processing.   
•	TF-IDF improves feature quality by reducing the influence of common words.    
•	Complement Naive Bayes is generally more robust when class distributions are imbalanced.    
•	Bernoulli Naive Bayes performs competitively despite using only binary word occurrence information.    
•	Error analysis provides valuable insights into model weaknesses and opportunities for improvement.   

## Dashboard / Output / Model  
**Model Comparison** 
| Model                   | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| ----------------------- | -------- | --------- | ------ | -------- | ------- |
| Multinomial Naive Bayes | 0.956033   | 0.957413    | 0.956033 | 0.956391   | 0.506659   |
| Complement Naive Bayes  | 0.959100   | 0.960794    | 0.959100 | 0.959488	   | 0.981008  |
| Bernoulli Naive Bayes   | 0.889571  | 0.887937   | 0.889571 | 0.887278   | 0.589576   |


## How to Run This Project 
Prerequisites

    •	Python 3.8+  
    •	Java 8 or Java 11  
    •	Apache Spark / PySpark  
    •	Google Colab or Jupyter Notebook 

**Step 1: Clone the Repository**  
    git clone https://github.com/yourusername/email-spam-detection-naive-bayes.git  
    cd email-spam-detection-naive-bayes

**Step 2: Install Dependencies**  
    pip install pyspark pandas numpy matplotlib seaborn scikit-learn

**Step 3: Upload Dataset**  
Place the dataset file:  
    emails.csv  
inside your working directory or upload it to Google Colab.

**Step 4: Run the Notebook**  
Open:   
    email-spam-detection-using-naive-bayes.ipynb   

Run all cells sequentially:  
    Runtime → Run All

**Step 5: View Results**  
The notebook will generate:  
•	Performance metrics  
•	Confusion matrices  
•	ROC curves  
•	Model comparison results  

## Results and Conclusion 
This project successfully demonstrates the application of Naive Bayes algorithms for large-scale email spam detection using PySpark.

**Key findings include:**

All three Naive Bayes variants effectively classify spam and legitimate emails.
TF-IDF features significantly improve classification performance.
PySpark enables scalable text preprocessing and distributed model training.
The best-performing model is automatically selected using the highest F1-Score and ROC-AUC metrics.

Overall, the project highlights the effectiveness of probabilistic machine learning approaches for email filtering and spam detection tasks.

## Future Work 

**Hyperparameter Optimisation**  
•	Use CrossValidator or TrainValidationSplit.   
•	Tune smoothing parameters and vocabulary size. 

**Additional Machine Learning Models**   
Compare performance with:  
•	Logistic Regression   
•	Random Forest   
•	Gradient Boosted Trees   
•	Support Vector Machines (SVM) 

**Real-World Email Data**  
Evaluate the model using:  
•	Enron Email Dataset   
•	Raw .eml email files   
•	MIME-formatted messages   

**Advanced Feature Engineering Include:**   
•	Subject line features   
•	Sender domain information  
•	Email metadata    
•	Header-based features    

**Handling Class Imbalance**   
•	Oversampling   
•	Undersampling   
•	Class weighting techniques   

**Model Deployment**   
•	Save trained pipelines using PySpark.   
•	Deploy via REST API.   
•	Integrate with email servers for real-time spam filtering.   

**Explainable AI**  
•	Identify words contributing most to spam predictions.   
•	Improve transparency and interpretability.




## Author and Contact 

**Author**

***Sakshi Ashok Hasurkar***  
AI & Data Analytics Enthusiast | Master's Student in Artificial Intelligence  

I am a Computer Engineer with experience in software testing and a strong interest in data analytics and machine learning. Currently pursuing a Master's in Artificial Intelligence at the University of East London, I am focused on building data-driven solutions and scalable analytics projects using tools like PySpark and Python.

- Master's in Artificial Intelligence – University of East London  
- 1+ year experience as Software Tester (NHS UK Project)  
- Skills: Python, PySpark, Data Analysis, Machine Learning  
-London, UK  

### Connect with Me
- LinkedIn: www.linkedin.com/in/sakshi-hasurkar-57b2412bb