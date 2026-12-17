use barellm_loader::ModelLoader;
use std::path::Path;

fn main() {
    println!("Testing .barellm loader with test.barellm...\n");
    
    match ModelLoader::open(Path::new("../../../test.barellm")) {
        Ok(loader) => {
            println!("✓ Opened .barellm file");
            
            match loader.load_config() {
                Ok(config) => {
                    println!("✓ Loaded config:");
                    println!("  - block_count: {}", config.block_count);
                    println!("  - trunk_layers: {}", config.trunk_layers);
                    println!("  - n_embd: {}", config.n_embd);
                    println!("  - n_experts: {}", config.n_experts);
                    println!("  - top_k: {}", config.top_k);
                    println!("\n✓ SUCCESS: .barellm loader working!");
                }
                Err(e) => {
                    println!("✗ Failed to load config: {}", e);
                }
            }
        }
        Err(e) => {
            println!("✗ Failed to open: {}", e);
        }
    }
}
