import numpy as np

class Graph:
    """
    The Graph to model the skeletons extracted by the open-pose
    """

    def __init__(self, strategy='uniform'):
        self.edges = self.get_edges()
        self.num_node = 33 # MediaPipe has 33 landmarks
        self.self_loops = [(i, i) for i in range(self.num_node)]
        self.A = self.get_adjacency_matrix(strategy)

    def get_edges(self):
        # MediaPipe Pose Connection Definitions (0-32)
        # These pairs define which joints are physically connected
        neighbor_link = [
            (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5),
            (5, 6), (6, 8), (9, 10), (11, 12), (11, 13),
            (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
            (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
            (18, 20), (11, 23), (12, 24), (23, 24), (23, 25),
            (24, 26), (25, 27), (26, 28), (27, 29), (28, 30),
            (29, 31), (30, 32), (27, 31), (28, 32)
        ]
        return neighbor_link

    def get_adjacency_matrix(self, strategy):
        valid_hop = 1
        hop_dis = np.zeros((self.num_node, self.num_node)) + np.inf
        transfer_mat = [np.linalg.matrix_power(self.normalize_digraph(self.get_edges() + self.self_loops), d) for d in range(valid_hop + 1)]
        arrive_mat = (np.stack(transfer_mat) > 0)
        
        for d in range(valid_hop, -1, -1):
            hop_dis[arrive_mat[d]] = d
            
        adjacency = np.zeros((valid_hop + 1, self.num_node, self.num_node))
        
        if strategy == 'uniform':
            for i in range(valid_hop + 1):
                adjacency[i][hop_dis == i] = 1
                adjacency[i] = self.normalize_digraph_adjacency(adjacency[i])
        elif strategy == 'distance':
             for i in range(valid_hop + 1):
                adjacency[i][hop_dis == i] = 1
                adjacency[i] = self.normalize_undigraph(adjacency[i])
        else:
            raise NotImplementedError

        return adjacency

    def normalize_digraph(self, edges):
        A = np.zeros((self.num_node, self.num_node))
        for i, j in edges:
            A[i, j] = 1
        dl = np.sum(A, 0)
        num_node = A.shape[0]
        Dn = np.zeros((num_node, num_node))
        for i in range(num_node):
            if dl[i] > 0:
                Dn[i, i] = dl[i]**(-1)
        AD = np.dot(A, Dn)
        return AD
        
    def normalize_digraph_adjacency(self, A):
        dl = np.sum(A, 0)
        num_node = A.shape[0]
        Dn = np.zeros((num_node, num_node))
        for i in range(num_node):
            if dl[i] > 0:
                Dn[i, i] = dl[i]**(-1)
        AD = np.dot(A, Dn)
        return AD

    def normalize_undigraph(self, A):
        Dl = np.sum(A, 0)
        num_node = A.shape[0]
        Dn = np.zeros((num_node, num_node))
        for i in range(num_node):
            if Dl[i] > 0:
                Dn[i, i] = Dl[i]**(-0.5)
        DAD = np.dot(np.dot(Dn, A), Dn)
        return DAD