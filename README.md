# Blindfolded Experts Generalize Better: <br>Insights from Robotic Manipulation and Videogames
Official PyTorch implementation of Blindfolded Experts (NeurIPS'25).

![Blindfolded Experts Overview](./figures/BF_method.png)

# Citation 
```
@article{zisselman2025blindfolded,
  title={Blindfolded Experts Generalize Better: Insights from Robotic Manipulation and Videogames},
  author={Zisselman, Ev and Mutti, Mirco and Francis-Meretzki, Shelly and Shafer, Elisei and Tamar, Aviv},
  journal={arXiv preprint arXiv:2510.24194},
  year={2025}
}
```

# Repository Structure

We have two sub-folders:
- **interactive_procgen**: Contain changes to the Procgen framework to support "blindfolded experts" data collection. 
- **procgen_gap**: Provides code for running experiments in the Procgen benchmark. 

<!-- # License

The majority of `gen_dgrl` code is licensed under CC-BY-NC, however portions of the project are available under separate license terms: In `procgen` subfolder, code for `DT` and `online` is licensed under the MIT license. The majority of `webShop` code is licensed under MIT license (see [webshop_LICENSE.md](./webShop/webshop_LICENSE.md)), with `train_choice_[il,bcq,cql].py` files licensed under Apache 2.0 license. -->
