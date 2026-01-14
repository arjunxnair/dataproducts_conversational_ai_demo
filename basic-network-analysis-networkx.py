# Databricks notebook source
# MAGIC %md 
# MAGIC # Graph analysis with NetworkX
# MAGIC
# MAGIC This notebook goes over basic graph analysis using NetworkX. NetworkX is a Python package for creating, manipulating, and studying the structure, dynamics, and functions of complex networks. The notebook uses examples from the [NetworkX documentation]() and also built-in datasets in Databricks.
# MAGIC
# MAGIC NetworkX is preinstalled in Databricks Runtime for Machine Learning. 
# MAGIC
# MAGIC ## What is graph analysis?
# MAGIC Graphs excel at representing and analyzing relationships between different entities. Using graphs is helpful to understanding and analyzing problems in many different businesses, such as transportation, logistics, communications networks, product recommendations, social networks, and many more.
# MAGIC
# MAGIC In a graph, the nodes or vertices represent entities that are linked in some way, and edges represent the links, or relationships, between entities. This notebook includes several examples.
# MAGIC
# MAGIC ## Requirements
# MAGIC This notebook requires Databricks Runtime for Machine Learning.
# MAGIC
# MAGIC ## Citation
# MAGIC * [NetworkX](https://networkx.org/documentation/stable/index.html). Aric A. Hagberg, Daniel A. Schult and Pieter J. Swart, “Exploring network structure, dynamics, and function using NetworkX”, in Proceedings of the 7th Python in Science Conference (SciPy2008), Gäel Varoquaux, Travis Vaught, and Jarrod Millman (Eds), (Pasadena, CA USA), pp. 11–15, Aug 2008.

# COMMAND ----------

# MAGIC %pip install networkx
# MAGIC
# MAGIC import pandas as pd
# MAGIC import networkx as nx
# MAGIC import matplotlib.pyplot as plt
# MAGIC import numpy as np

# COMMAND ----------

# MAGIC %md ## Part 1. Basic examples
# MAGIC This section shows some examples of basic graph properties using graphs that are built in to NetworkX. The first example is a simulated internet graph. The nodes represent hosts (computers or other devices), and the edges represent links between the hosts.

# COMMAND ----------

# MAGIC %md ### Create the network

# COMMAND ----------

EX_1 = nx.random_internet_as_graph(50, seed=1)

# COMMAND ----------

# MAGIC %md ### Draw the network using NetworkX and Matplotlib

# COMMAND ----------

# Create a new Axes object
fig, ax = plt.subplots()

# Draw the graph using the Axes object
nx.draw_networkx(EX_1)

# Display the plot
plt.show()

# COMMAND ----------

# MAGIC %md ### Some basic network analysis
# MAGIC The degree of a node in an undirected network is the number of edges connected to that node. The following command displays the degree of each node in the network.

# COMMAND ----------

sorted(EX_1.degree, key=lambda x: x[1], reverse=True)

# COMMAND ----------

# MAGIC %md #### Neighbors of a node
# MAGIC
# MAGIC The `all_neighbors` command shows all of the nodes that are directly linked to the node specified. In the example below, all the neighbors to which node 6 is linked are shown in the output.

# COMMAND ----------

print([p for p in nx.all_neighbors(EX_1, 6)])

# COMMAND ----------

# MAGIC %md #### Radius, diameter, eccentricity and other measures
# MAGIC See the Databricks documentation ([AWS](https://docs.databricks.com/en/machine-learning/graph-analysis.html) | [Azure](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/graph-analysis) | [GCP](https://docs.gcp.databricks.com/en/machine-learning/graph-analysis.html)) for details of the following properties.

# COMMAND ----------

print(f"diameter: {nx.diameter(EX_1)}")
print(f"density: {nx.density(EX_1)}")

# COMMAND ----------

# MAGIC %md #### Shortest path
# MAGIC The shortest path algorithm finds the shortest path between two nodes. The result shows the nodes along the path.

# COMMAND ----------

nx.shortest_path(EX_1, 33, 47)

# COMMAND ----------

# MAGIC %md #### Small world networks
# MAGIC Many real-world networks are "small world" networks, characterized by densely connected subnetworks and a low average shortest path distance. The `omega` function in NetworkX is a measure of how closely a graph represents a small world. For more information, see the [NetworkX omega documentation](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.smallworld.omega.html).
# MAGIC
# MAGIC

# COMMAND ----------

# omega is a measure related to small-world graphs. A value of omega that is close to 0 indicates a small-world graph.

nx.omega(EX_1)

# COMMAND ----------

# MAGIC %md #### Degree distribution
# MAGIC The degree distribution of a network is the number of nodes of each degree. The degree distribution is an important characteristic of a network and indicates if the network 
# MAGIC

# COMMAND ----------

degree_sequence = sorted((d for n, d in EX_1.degree()), reverse=True)

fig = plt.figure(figsize=(8, 8))
axgrid = plt.GridSpec(6, 4)

ax1 = fig.add_subplot(axgrid[3:, :2])
ax1.plot(degree_sequence, marker="o")
ax1.set_title("Degree rank plot")
ax1.set_ylabel("Degree")
ax1.set_xlabel("Rank")

ax2 = fig.add_subplot(axgrid[3:, 2:])
ax2.bar(*np.unique(degree_sequence, return_counts=True))
ax2.set_title("Degree histogram")
ax2.set_xlabel("Degree")
ax2.set_ylabel("# of nodes")

fig.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md ## Part 2. Analyzing flight data
# MAGIC The rest of this notebook analyzes flight data using a dataset that is built into Databricks. 

# COMMAND ----------

# MAGIC %md ### Load and view data

# COMMAND ----------

# Load the dataset into a Pandas DataFrame and review the data

df = pd.read_csv("/databricks-datasets/asa/airlines/2007.csv")
df

# COMMAND ----------

# MAGIC %md ### Create the graph
# MAGIC For flight data such as this dataset, the direction is important. A flight from San Francisco to Los Angeles is not equivalent to a flight from Los Angeles to San Francisco. To represent this dataset, you must create a directed graph, called a DiGraph in NetworkX.
# MAGIC
# MAGIC Use the `from_pandas_edgelist` method to create a NetworkX DiGraph. For details, see the [NetworkX documentation](https://networkx.org/documentation/stable/reference/generated/networkx.convert_matrix.from_pandas_edgelist.html).

# COMMAND ----------

# The dataset has many columns of information about each flight. To illustrate graph analysis, this notebook focuses only on the origin and destination airport for each flight.
df = df[["Origin", "Dest"]]

A = nx.from_pandas_edgelist(df, source='Origin', target='Dest', create_using=nx.DiGraph())

# COMMAND ----------

# MAGIC %md #### Degree centrality 
# MAGIC Degree centrality is a measure of the number of nodes that a node is connected to. The results from the following cell show that busy hub airports such as Atlanta (ATL), Chicago O'Hare (ORD), and Dallas-Fort Worth (DFW) have the highest degree centrality.

# COMMAND ----------

dict(sorted(nx.degree_centrality(A).items(), key=lambda item: item[1], reverse=True))

# COMMAND ----------

# MAGIC %md #### In-degree and out-degree
# MAGIC Directed graphs use in-degree (the number of edges pointing to a node) and out-degree (the number of edges pointing away from a node). NetworkX provides functions to directly view the in-degree and out-degree of each node.

# COMMAND ----------

dict(sorted(A.out_degree(), key=lambda item: item[1], reverse=True))


# COMMAND ----------

# MAGIC %md #### Some data pre-processing
# MAGIC In this section, you process the data to group flights by route and select a subset to create a smaller table for example purposes.

# COMMAND ----------

# Convert Pandas DataFrame 'pdf' to Spark DataFrame
spark_df = spark.createDataFrame(df)

# Save the Spark DataFrame as a table
# Change the table name to a location in Unity Catalog that you have access to
spark_df.write.mode("overwrite").saveAsTable("docs.flight_data.all_airports")

# COMMAND ----------

# MAGIC %sql
# MAGIC DROP TABLE IF EXISTS docs.flight_data.sw_group
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE TABLE docs.flight_data.sw_group AS (
# MAGIC SELECT Origin, Dest, COUNT(*) AS count
# MAGIC FROM docs.flight_data.all_airports
# MAGIC WHERE Origin IN ("LAX", "LAS", "SAN", "SFO", "PHX")
# MAGIC AND Dest IN ("LAX", "LAS", "SAN", "SFO", "PHX")
# MAGIC GROUP BY Origin, Dest
# MAGIC ORDER BY COUNT DESC) 

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM docs.flight_data.sw_group

# COMMAND ----------

# MAGIC %md As noted in the results of the previous cell, the cell results have been stored in the PySpark DataFrame `_sqldf`. The next cell uses that DataFrame.

# COMMAND ----------

df = _sqldf.toPandas()

# alternate code to create df
# df = spark.table("docs.flight_data.sw_group").toPandas()

SW = nx.from_pandas_edgelist(
    df,
    source='Origin',
    target='Dest',
    edge_attr='count',
    create_using=nx.DiGraph()
)

weights=list(nx.get_edge_attributes(SW, 'count').values())
weights = [w / 1000 for w in weights]
       
# Create a new Axes object
fig, ax = plt.subplots()

# Draw the graph using the Axes object
nx.draw_networkx(SW, ax=ax, with_labels=True, node_size=800, node_color="yellow", width=weights)
# Display the plot
plt.show()
