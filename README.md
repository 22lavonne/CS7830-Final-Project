# CS7830-Final-Project: Malware Classification using Machine Learning
This project uses the logistic regression, random forest, and neural network machine learning models for the purpsoe of malware classification. The dataset used contains a repository of Unix based executables, both malicious and benign, and the ontology from my research was used to extract the features from these executables for the models to use.

The code in this repository contains files that utilize the logistic regression, random forest, and neural network machine learning algorithms, as well as the code required for the feature extraction from the executables. The machine learning models were implemented through sklearn, with the tutorials that were used and adapted included in a link to the top of each of those three files.

## Directory Information
- Root Directory:
    - Machine learning scripts: contains the implementation of the three machine learning algorithms for the report. Also includes all the figures and stats that are found in the report plus some additional figures that went unused.
         - `logistic_regression.py`
         - `neural_network.py`
         - `random_forest.py`
    - `dataset.csv`: the csv file that contains all the features for the data used by the models.
    - `requirements.txt`: includes all the requirements needed for the virtual environment to run the files within this directory (including the ghidra and ontology related dependencies needed for the feature extraction).
- Feature-extraction-code: contains all the files that were used for the feature extraction from the executables to the csv file.
    - `ontology/`: contains the ontology file in the ttl format. Used by the knowledge graph materialization script to make the knoweldge graph for each executable.
    - `queries/`: contains a file listing all the SPARQL queries that were used for the feature extraction.
    - `scripts_for_ghidra/`: contains the scripts from my research to extract the data from the executable and materialize the knowledge graph from the executable using the ontology.
    - `test-files/`: the directory that the headless script looks for the executables. Will create Ghidra projects for each executable during the execution of the headless script.
    - `dataset_builder.py`: takes the materialized knowledge graph and extracts the features out of it using SPARQL queries, then formats the results into the csv file.
    - `driver.py`: loops through all the executables in the test-files directory and runs the headless script on them to go through the process of adding the data to the csv file.
    - `ghidra_headless_script.py`: for the executable passed in, it opens a new ghidra project, analyzes the current executable through Ghidra's standard analysis, analyzes the executable through GhidrAssist's semantic analysis, then run the extraction and materialization scripts to get the knowledge graph, then run the dataset builder script to add a new entry to the csv file. 

#### (NOTE: the test files directory is either empty or only contains three files because the full list of executables tested contains live malware (and I don't want to submit malware for part of an assignment). So, the feature extraction code was run within a kali linux virtual machine, and the list of executables used were only put into that VM. The names of all the executables used are still in the `dataset.csv` file and can be found here: https://github.com/nimrodpar/Labeled-Elfs.) The script usually makes project folders that have a bunch of Ghidra specific information in there, but those were removed to reduce the amount of files submitted in Pilot.