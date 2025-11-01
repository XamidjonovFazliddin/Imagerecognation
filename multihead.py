import torch
from torch import nn
from torch.nn import functional as F

block_size  = 10
d_in = 5
d_out = 4 
heads = 2
dropout = 0.2
batch_size = 1

class MyMultiHeadAttentionV2(nn.Module):

  def __init__(self, block_size, d_in, d_out, heads, dropout):
    super().__init__()

    assert d_out % heads == 0, "d_out  headsga bo'linishi shart"


    self.heads = heads
    self.d_out = d_out
    self.head_dim = d_out // heads

    self.query = nn.Linear(d_in, d_out, bias=False)
    self.key = nn.Linear(d_in, d_out, bias=False)
    self.value = nn.Linear(d_in, d_out, bias=False)
    self.proj = nn.Linear(d_out, d_out)

    self.dropout = nn.Dropout(dropout)
    self.register_buffer('mask', torch.triu(torch.ones(block_size, block_size), diagonal=1))


  def forward(self, x):


    B, T, C = x.shape

    q = self.query(x)
    k = self.key(x)
    v = self.value(x)

    q = q.view(B, T, self.heads, self.head_dim)
    k = k.view(B, T, self.heads, self.head_dim)
    v = v.view(B, T, self.heads, self.head_dim)

    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)


    attention_score = q @ k.transpose(-2, -1) * (self.head_dim ** -0.5)
    attention_score = attention_score.masked_fill(self.mask.bool()[:T, :T], float('-inf'))
    attention_weights = F.softmax(attention_score, dim=-1)

    context_vector = attention_weights @ v

    context_vector = context_vector.transpose(1, 2)
    context_vector = context_vector.contiguous().view(B, T, self.d_out)

    out = self.proj(context_vector)

    return out, attention_weights
  
my_attention = MyMultiHeadAttentionV2(block_size, d_in, d_out, heads, dropout)

data = torch.rand((batch_size, block_size, d_in))

result = my_attention(data)

print(result)