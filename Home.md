Welcome to the gitLearnings wiki!
*Ankita's first wiki page


The ratio of the momentum to the velocity is
the relativistic mass, m.

![f1]

And the relativistic mass and the relativistic
kinetic energy are related by the formula:

![f2]

Einstein wanted to omit the unnatural second term
on the right-hand side, whose only purpose is
to make the energy at rest zero, and to declare
that the particle has a total energy, which obeys:
![f3] which is a sum of the rest energy ![f4]
and the kinetic energy.

[f1]: https://chart.apis.google.com/chart?cht=tx&chl=m=\frac{m_0}{\sqrt{1-{\frac{v^2}{c^2}}}}
[f2]: http://chart.apis.google.com/chart?cht=tx&chl=E_k=mc^2-m_0c^2
[f3]: http://chart.apis.google.com/chart?cht=tx&chl=E=mc^2
[f4]: http://chart.apis.google.com/chart?cht=tx&chl=m_0c^2


# The Big Picture: Adding Information to the Model

SportlogiQs data give a lot of information about a sport. A key research project for applying reinforcement learning is to build more and more powerful Markov game models by *incorporating more and more of the information that SportlogiQs data provide.*

For example, in our original NHL Markov game model, [UAI 2015](http://www.auai.org/uai2015/proceedings/papers/130.pdf), we included no spatial information and time only by which period the game was in. Our neural net model from [IJCAI 2018](https://www.ijcai.org/proceedings/2018/478) includes more information, namely space and time indices and quantities computed from them (e.g. velocity). 

We identified the *identity of the teams and players* performing an action as the most promising next item of information to include in a Markov game model. 

## Indicator/Presence Variables

A common way in statistics and sports analytics to add identify information is to use Boolean variables aka indicator variables, dummy variables. For example if we have 30 teams, we can use thirty Boolean variables ![f5]  such that if team 1 plays team 2, then <math>t*1 = t*2=1 and t*i=0 </math>for all other variables. We can then treat the team variables as part of the input variables. Similarly we can introduce Boolean player variables $p*1,\ldots,p_n$. For example, [the adjusted plus-minus metric](https://arxiv.org/abs/1201.0317) builds a regression model where the dependent variable is the current goal differential and the independent variable are Boolean player variables. The learned weights can be taken as a measure of how much a player is contributing to a goal differential. Such weights are often called "player effects" or "team effects". Another recent example is the use of team variables in the [ghosting paper by Patrick Lucey et al](http://www.sloansportsconference.com/content/data-driven-ghosting-using-deep-imitation-learning/). They use Boolean team variables as input to a neural net. 

Using indicator variables is fine as far as it goes. One problem is that discrete 0-1 variables are less than ideal for models designed for continuous variables like neural nets. Another is that they do not capture ways in which two entities are statistically similar. In particular, we may want to build models that can generalize from situations that involve one player to others that involve similar players. There are several ways to achieve this generalization.

## Similarity-Based Models

We can distinguish 3 classes of similarity-based models.

1. Hierarchical models
2. Kernel models
3. Embeddings

### Hierarchical Models

Generalization can be achieved in a regression-type model using **hierarchical or shrinkage models** (see paper hierarchical-models.pdf). For example, we may introduce a Boolean variable for a player's team, line, and id. The model is regularizes so that the team variable captures what is common to all players from a team, the line variable what is common to a line but different from a team, and the player variable what is common to the situations where they player is present, but different from his team and line. (Note: this is a class or group hierarchy, not a task hierarchy as in RL).

A sophisticated version is the [hierarchical hidden Markov model](https://wiki.math.uwaterloo.ca/statwiki/index.php?title=an_HDP-HMM_for_Systems_with_State_Persistence#Hierarchical_Dirichlet_Processes). Pascal provided a reference to a [RL version](http://papers.nips.cc/paper/3780-the-infinite-partially-observable-markov-decision-process.pdf). 

### Kernel Models

Suppose we directly compute a similarity metric among individuals from their observed behaviour. For example, we may use the bi-simulation or earth-mover metric that Norm has mentioned. Then we could use this in different ways, including.

- Clustering: use the distance matrix to cluster the individuals (e.g. players). Then instead of using player indicator variables, use the cluster of the player.
- Form a nearest-neighbour type of prediction by using a similarity-weighted average of other players to predict the behaviour of one. Pascal explained his [on-line transfer model](https://cs.uwaterloo.ca/~ppoupart/publications/activity-recognition/online-bayesian-transfer.pdf) that has this flavour. 

## Embeddings

*In neural nets, the current state of the art for capturing similarities between discrete entities is to learn embeddings.*

An embedding for an entity *e* a *k*-dimensional real-valued vector, where *k* is a hyperparameter. The famous word2vec embeddings map each word of English to a vector of numbers—there*‘*s even an embedding for "oliver". [Mercer*‘*s Theorem](https://en.wikipedia.org/wiki/Mercer's_theorem) states that a kernel (similarity measure) between two entities can be represented by embedding each entity in a real-valued vector and then using Euclidean distance on the embeddings. In this sense we can think of learning embeddings as learning kernels or similarity measures. They are learned in such a way to guarantee that similar embeddings represent similar behaviour.

## Learning Embeddings

A very popular approach to learning embedding has been the *skip-gram model* [Tutorial](http://mccormickml.com/2016/04/19/word2vec-tutorial-the-skip-gram-model/). There are many details, but the basic idea that we can use is as follows.

1. Pick a *prediction task* that is meaningful for your domain. For example, we may aim to predict what action a player will do next given the current match state.
2. Set up a neural net where Boolean input variable are connected to *k* hidden nodes, which are then connected to the target output node. This makes the neural net map each discrete entity *e* to a *k*-dimensional vector of hidden node activation values $v(e)$ , in such a way that the target can be predicted from the *k*-dimensional vector $v(e)$ (rather than the Boolean input nodes directly). 
3. Next time you want to make a prediction based on the presence of entity *e*, use $v(e)$ as input rather than the Boolean variable $e=1$. For example if the Canucks are represented by the embedding $(0,1,-3,4)$ and they are currently in possession of the puck, we input to the neural net the vector $(0,1,-3,4)$ rather than *Canucks=1*. 

## Generative Models and Variational Auto-Encoders

Skip-gram models generate embeddings that help with a discriminative prediction task. The most advanced method generates embeddings that help with a generative modelling task, that is, producing a distribution over entities. This distribution can be conditional on given information. For example, we may want to produce a distribution over players given the current match state and puck location. I will briefly outline the general idea, then review our discussion on applying it. Here's a short clear [tutorial on variational auto-encoders](https://arxiv.org/abs/1606.05908) for further reference. 

To produce samples of players, we could proceed as follows.

1. Learn a mapping *f(z)* from a value *z* to a player (using for instance a neural net). This is called *decoding.*
2. Sample a *z*-value from a known distribution p(z) (i.e. Gaussian). 
3. Return the player *f(z)*.

That is in a nutshell how sampling from a variational auto-encoder works. The problem is that if we want to compute the *P(i)*probability of a player *i* under this scheme, we need to integrate over all the possible *z*-values that could produce the player, i.e. *f(z)=i*. The resulting integral is

$P(i)=\int_{-\infty}^{\infty}p(z) P(f(z)=i) dz$

This can be addressed by learning an encoding *Q(z|i)* that is likely to produce *z*-values that are likely to produce *i*. For example, Q(z|i) could be a Gaussian distribution with parameters $\mu(i),\sigma(i)$ such that computing the expected value $\int_{\infty}^{\infty} Q(z|i) \times P(f(z)=i) dz \approx P(i)$ is a good approximation to the player probability we seek. In that case we can think of the two numbers $\mu(i),\sigma(i)$ as a 2-dimensional embedding for player *i*. 

More details on how to use embeddings for team sports is summarized in our [discussion page](https://bitbucket.org/sportlogiqteam/spg-sfu-waterloo-project/src/master/embeddings/discussion.md).


[f5]: http://chart.apis.google.com/chart?cht=tx&chl=t*1,\ldots,t*{30}