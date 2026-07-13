import torch
from transformers import ( AutoTokenizer,AutoModelForCausalLM,
    Trainer,TrainingArguments,DataCollatorForLanguageModeling
)
from peft import LoraConfig,get_peft_model
import pandas as pd
from datasets import load_dataset


model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


model = AutoModelForCausalLM.from_pretrained(
    model_name
)

import pandas as pd

data = {
    "Question": [
        "What is the name of the school?",
        "Where is the school located?",
        "What is the school's contact number?",
        "What is the school's email address?",
        "What are the school timings?",
        "When does the academic year start?",
        "When does the academic year end?",
        "What curriculum does the school follow?",
        "Is the school co-educational?",
        "What classes are offered?",
        "What is the admission process?",
        "What documents are required for admission?",
        "What is the age requirement for Grade 1?",
        "When do admissions open?",
        "Is there an entrance exam?",
        "How can I apply for admission?",
        "What are the tuition fees?",
        "Are scholarships available?",
        "Is transportation available?",
        "What are the transport charges?",
        "Does the school provide uniforms?",
        "Where can uniforms be purchased?",
        "Does the school have a library?",
        "What are the library timings?",
        "Does the school have science laboratories?",
        "Does the school have computer labs?",
        "Is Wi-Fi available on campus?",
        "Does the school have sports facilities?",
        "Which sports are available?",
        "Are extracurricular activities offered?",
        "Does the school have music classes?",
        "Does the school have dance classes?",
        "Does the school have art classes?",
        "Are field trips organized?",
        "Does the school have a canteen?",
        "Is healthy food served?",
        "Does the school have CCTV surveillance?",
        "Are security guards available?",
        "How are emergencies handled?",
        "Does the school provide medical facilities?",
        "Is there a school nurse?",
        "What is the student-teacher ratio?",
        "How many teachers are there?",
        "What qualifications do teachers have?",
        "Are parent-teacher meetings conducted?",
        "How often are PTMs held?",
        "How are student performances evaluated?",
        "How many exams are conducted annually?",
        "Are online classes available?",
        "Does the school use smart classrooms?",
        "How can parents track attendance?",
        "How is attendance recorded?",
        "What is the minimum attendance required?",
        "How can students access study materials?",
        "Does the school provide online homework?",
        "Are assignments graded?",
        "Does the school have a school app?",
        "Can fees be paid online?",
        "What payment methods are accepted?",
        "Is there a refund policy?",
        "Does the school celebrate annual day?",
        "Are cultural events organized?",
        "Does the school celebrate sports day?",
        "Is there a student council?",
        "How are student leaders selected?",
        "Does the school have clubs?",
        "Which clubs are available?",
        "Does the school provide career guidance?",
        "Are counseling services available?",
        "Does the school support special needs students?",
        "Is hostel facility available?",
        "Are day-care facilities available?",
        "What languages are taught?",
        "Is second language mandatory?",
        "Does the school conduct Olympiads?",
        "Are coaching classes available?",
        "Does the school provide remedial classes?",
        "How can parents contact teachers?",
        "What is the school's website?",
        "Does the school have social media pages?",
        "How can complaints be submitted?",
        "How can feedback be provided?",
        "Does the school have an anti-bullying policy?",
        "What disciplinary actions are followed?",
        "Are mobile phones allowed?",
        "Can students bring laptops?",
        "Is there a lost and found office?",
        "How are holidays announced?",
        "Where can I download the academic calendar?",
        "How can I check examination schedules?",
        "How are report cards distributed?",
        "Can students participate in competitions?",
        "Does the school organize educational tours?",
        "What are the school holidays?",
        "How do I transfer my child to another school?",
        "How can I request a Transfer Certificate?",
        "Does the school issue Bonafide Certificates?",
        "How can I obtain a duplicate ID card?",
        "How do I contact the principal?",
        "Can I schedule a campus visit?"
    ],

    "Answer": [
        "The school's name is ABC Public School.",
        "The school is located in Hyderabad, Telangana.",
        "You can contact the school at +91-9876543210.",
        "The email address is info@abcschool.edu.",
        "School timings are from 8:30 AM to 3:30 PM.",
        "The academic year starts in June.",
        "The academic year ends in April.",
        "The school follows the CBSE curriculum.",
        "Yes, it is a co-educational school.",
        "Classes are offered from Nursery to Grade 12.",
        "Admission involves application submission and document verification.",
        "Birth certificate, previous report card, Aadhaar, and passport photos are required.",
        "Students should be at least 6 years old.",
        "Admissions usually open in January.",
        "Yes, an entrance test may be conducted.",
        "Applications can be submitted online or offline.",
        "Fee details are available at the school office.",
        "Yes, scholarships are available for eligible students.",
        "Yes, bus transportation is available.",
        "Transport charges depend on the route.",
        "Yes, school uniforms are compulsory.",
        "Uniforms can be purchased from the authorized vendor.",
        "Yes, the school has a well-stocked library.",
        "Library timings are from 9:00 AM to 4:00 PM.",
        "Yes, science laboratories are available.",
        "Yes, modern computer labs are available.",
        "Yes, Wi-Fi is available for educational purposes.",
        "Yes, various sports facilities are available.",
        "Football, Cricket, Basketball, Volleyball, and Athletics are offered.",
        "Yes, many extracurricular activities are conducted.",
        "Yes, music classes are available.",
        "Yes, dance classes are available.",
        "Yes, art classes are available.",
        "Yes, educational field trips are organized.",
        "Yes, the school has a hygienic canteen.",
        "Yes, nutritious food is served.",
        "Yes, CCTV cameras monitor the campus.",
        "Yes, trained security personnel are available.",
        "Emergency response procedures are in place.",
        "Yes, first-aid and medical assistance are available.",
        "Yes, a qualified nurse is available.",
        "The average student-teacher ratio is 25:1.",
        "The school has experienced teaching staff.",
        "Teachers are professionally qualified and experienced.",
        "Yes, parent-teacher meetings are regularly conducted.",
        "PTMs are generally held every quarter.",
        "Performance is evaluated through exams and assignments.",
        "There are periodic assessments and annual exams.",
        "Yes, online classes are available when required.",
        "Yes, smart classrooms are available.",
        "Attendance can be viewed through the parent portal.",
        "Attendance is recorded digitally every day.",
        "Students must maintain at least 75% attendance.",
        "Study materials are available through the school portal.",
        "Yes, homework is assigned online.",
        "Yes, assignments contribute to overall grades.",
        "Yes, a school mobile app is available.",
        "Yes, fees can be paid online.",
        "UPI, Debit Card, Credit Card, and Net Banking are accepted.",
        "Refunds are subject to school policy.",
        "Yes, Annual Day is celebrated every year.",
        "Yes, cultural events are organized regularly.",
        "Yes, Sports Day is celebrated annually.",
        "Yes, the school has a student council.",
        "Student leaders are elected or nominated.",
        "Yes, several clubs are available.",
        "Science, Literary, Eco, Coding, and Music clubs are available.",
        "Yes, career guidance programs are conducted.",
        "Yes, counseling services are available.",
        "Yes, support is provided for special needs students.",
        "No hostel facility is currently available.",
        "No day-care facility is available.",
        "English, Hindi, Telugu, and Sanskrit are taught.",
        "Yes, a second language is compulsory.",
        "Yes, Olympiad exams are conducted.",
        "Yes, coaching is available for competitive exams.",
        "Yes, remedial classes are provided.",
        "Parents can contact teachers via the school app or email.",
        "The official website is www.abcschool.edu.",
        "Yes, the school is active on social media.",
        "Complaints can be submitted to the administration office.",
        "Feedback can be submitted online or in writing.",
        "Yes, the school has a strict anti-bullying policy.",
        "Disciplinary actions follow school regulations.",
        "No, mobile phones are generally not allowed.",
        "Laptops are allowed only with permission.",
        "Yes, the school has a lost and found section.",
        "Holiday notices are shared via the school portal.",
        "The academic calendar is available on the school website.",
        "Exam schedules are published on the student portal.",
        "Report cards are issued after each term.",
        "Yes, students are encouraged to participate in competitions.",
        "Yes, educational tours are organized annually.",
        "Holiday lists are published before the academic year.",
        "Transfer requests can be made through the administration office.",
        "Transfer Certificates can be requested from the office.",
        "Yes, Bonafide Certificates are issued upon request.",
        "Duplicate ID cards can be requested at the administration office.",
        "Appointments with the principal can be scheduled through the office.",
        "Yes, campus visits can be scheduled in advance."
       
    ]
}

df = pd.DataFrame(data)
df.to_json("train_data.json",orient="records",indent=4)
#load our custom dataset
dataset=load_dataset("json",data_files="train_data.json")
print(dataset)
#data preprocessing formatting
def formatting(data):
  return{"text":f"Question: {data['Question']} Answer: {data['Answer']}"}
dataset=dataset['train'].map(formatting)
print(dataset)
#tokenization
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token=tokenizer.eos_token
def tokenize(prompt):
  result=tokenizer(prompt['text'],padding="max_length",truncation=True,max_length=128)
  result['labels']=result["input_ids"].copy()
  return result
dataset=dataset.map(tokenize)
print(dataset)
config=LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj","v_proj"],
    bias="none",
    task_type="CAUSAL_LM"
)
model=get_peft_model(model,config)
print(model.print_trainable_parameters())
#Data collator
data_collator=DataCollatorForLanguageModeling(tokenizer,mlm=False)
#training arguments
training_args=TrainingArguments(
    output_dir="./outputs",
    num_train_epochs=5,
    per_device_train_batch_size=1,
    learning_rate=2e-5,
    logging_strategy="steps",
    fp16=True
)
#train the model with our custom dataset
trainer=Trainer (
    model=model,  args=training_args,
    train_dataset=dataset,
    data_collator=data_collator
)
trainer.train()

model.save_pretrained("tinyllama_adapter")
tokenizer.save_pretrained("tinyllama_adapter")

device=next(model.parameters()).device
prompt="""
Question:
Does the school have social media pages?
Answer:
"""
inputs=tokenizer(prompt,return_tensors="pt")
inputs={k:v.to(device) for k,v in inputs.items()}
output=model.generate(**inputs,max_new_tokens=100)
print(tokenizer.decode(output[0],skip_special_tokens=True))
