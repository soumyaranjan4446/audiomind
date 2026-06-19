from FlagEmbedding import BGEM3FlagModel
from app.config import EMBEDDING_MODEL_NAME

class EmbeddingEngine:
    def __init__(self):
        # use_fp16=True maximizes embedding speed on modern CPUs/GPUs
        self.model = BGEM3FlagModel(EMBEDDING_MODEL_NAME, use_fp16=True)

    def encode(self, text: str):
        output = self.model.encode_queries([text], return_dense=True, return_sparse=True)
        
        dense_vec = output['dense_vecs'][0].tolist()
        lexical_dict = output['lexical_weights'][0]
        
        sparse_indices = [int(k) for k in lexical_dict.keys()]
        sparse_values = [float(v) for v in lexical_dict.values()]
        
        return dense_vec, sparse_indices, sparse_values

embedder = EmbeddingEngine()